import os
#os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6"

from typing import Tuple, List, Union, Dict
import torch
import time
import wandb
import json
from torch import nn, Tensor, autograd
from torch.utils.data import DataLoader
from torchtext.vocab import Vocab
from omegaconf import DictConfig
from hydra.utils import instantiate
import logging
from pathlib import Path
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from torch.utils.data import default_collate
import numpy as np
from src.utils.utils import (
    Batch,
    subsequent_mask,
    printer,
    compute_grad_norm,
    to_html_table,
)

SNAPSHOT_KEYS = set(["EPOCH", "OPTIMIZER", "LR_SCHEDULER", "MODEL", "LOSS"])

def convert_to_corners(x, y, w, h):
    # 计算左上角和右下角坐标
    x1 = x - w / 2
    y1 = y - h / 2
    x2 = x + w / 2
    y2 = y + h / 2
    return x1, y1, x2, y2
class Trainer:
    def __init__(
        self,
        device: int,
        vocab_structure: Vocab,
        model: nn.Module,
        log: logging.Logger,
        exp_dir: Path,
        snapshot: Path = None,
        model_weights: Path = None,  # only for testing
    ) -> None:
        # https://discuss.pytorch.org/t/extra-10gb-memory-on-gpu-0-in-ddp-tutorial/118113
        torch.cuda.set_device(device)  # master gpu takes up extra memory
        torch.cuda.empty_cache()

        self.device = device
        self.log = log
        self.exp_dir = exp_dir
        self.vocab_structure = vocab_structure
        self.padding_idx = vocab_structure(["<pad>"])[0]
        self.criterion = nn.CrossEntropyLoss(ignore_index=self.padding_idx)
        self.criterion_box = nn.L1Loss()
        assert snapshot is None or model_weights is None

        self.model = model
        if snapshot is not None and snapshot.is_file():
            self.snapshot = self.load_snapshot(snapshot)
            self.model.load_state_dict(self.snapshot["MODEL"])
            self.start_epoch = self.snapshot["EPOCH"]
        elif model_weights is not None and model_weights.is_file():
            self.load_model(model_weights)
            self.snapshot = None#我加的
            self.start_epoch = 0
        else:
            self.snapshot = None
            self.start_epoch = 0

        self.model = DDP(self.model, device_ids=[device])

    def batch_inference(self, batch: Batch) -> Tuple[Tensor,Tensor, Tensor]:
        if batch.target == "structure":
            structure_pred = self.model(
                batch.img,
                batch.structure_src,
                batch.structure_casual_mask,
                batch.structure_padding_mask,
                batch.box_casual_mask,
                batch.box_padding_mask,
            )
            loss = self.criterion(structure_pred["structure"].permute(0, 2, 1), batch.structure_tgt)
            valid_values = []
            valid_labels = []
            for i in range(len(batch.name)):
                n = batch.bbox_len[i]
                # 选择前 n 个元素（可以选择预测值或真实值，这里我们以真实值为例）
                true_values_n = batch.bbox[i, :n]
                # 将选择的值添加到列表中
                valid_values.append(true_values_n)
                valid_labels_n = structure_pred["box"][i, :(n  // 4)]
                # 将选择的值添加到列表中
                valid_labels.append(valid_labels_n)
            # 使用 torch.cat 将所有有效值拼接成一个一维向量
            valid_values_tensor = torch.cat(valid_values)
            valid_labels = torch.cat(valid_labels)
            valid_values_tensor = valid_values_tensor.view(-1,4).to(structure_pred["box"].device)
            loss2 = self.criterion_box(valid_labels, valid_values_tensor)
            #loss += weight_box * loss2
        else:
            raise NotImplementedError

        return loss,loss2, structure_pred["structure"]

    def train_epoch(self, epoch: int, grad_clip: float, target: str):
        start = time.time()
        total_token = 0
        total_loss = 0.0

        # load data from dataloader
        for i, obj in enumerate(self.train_dataloader):
            batch = Batch(
                device=self.device,
                padding_idx=self.padding_idx,
                name=obj[1]["filename"],
                target=target,
                img=obj[0],
                structure=obj[1]["html_structure"] if target == "structure" else None,
                bbox = obj[1]["bbox"],
                bbox_len = obj[1]["bbox_len"]
            )

            

            # with autograd.detect_anomaly():
            loss,loss_box, _ = self.batch_inference(batch)
            strloss = loss
            box_weight = 10
            loss += loss_box * box_weight
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=grad_clip)
            self.optimizer.step()

            total_token += batch.ntoken_structure
            loss = loss.detach().cpu().data
            total_loss += loss * batch.ntoken_structure

            if i % 10 == 0:
                grad_norm = compute_grad_norm(self.model)
                lr = self.optimizer.param_groups[0]["lr"]
                elapsed = time.time() - start
                self.log.info(
                    printer(
                        self.device,
                            f"Epoch {epoch} Step {i + 1}/{len(self.train_dataloader)} | "
                            f"Loss {loss:.4f} ({total_loss / total_token:.4f}) | "
                            f"Grad norm: {grad_norm:.3f} | "
                            f"{total_token / elapsed:6.1f} tokens/s | "
                            f"lr {lr:5.1e} | "
                            f"loss_s {(loss - loss_box * box_weight):.4f} | "
                            f"loss_box {(loss_box * box_weight):.4f}"  # 在这里添加 loss_box 变量
                        )
                )
        self.lr_scheduler.step()

        return total_loss, total_token

    def train(
        self,
        train_dataloader: DataLoader,
        valid_dataloader: DataLoader,
        train_cfg: DictConfig,
        valid_cfg: DictConfig,
    ):
        self.train_dataloader = train_dataloader
        self.valid_dataloader = valid_dataloader
        self.optimizer = instantiate(
            train_cfg.optimizer, params=self.model.parameters()
        )

        self.lr_scheduler = instantiate(
            train_cfg.lr_scheduler, optimizer=self.optimizer
        )

        if self.snapshot is not None:
            self.optimizer.load_state_dict(self.snapshot["OPTIMIZER"])
            self.lr_scheduler.load_state_dict(self.snapshot["LR_SCHEDULER"])

        best_loss = float("inf")
        self.model.train()
        for epoch in range(self.start_epoch, train_cfg.epochs):
            train_dataloader.sampler.set_epoch(epoch)
            epoch_loss, epoch_token = self.train_epoch(
                epoch,
                grad_clip=train_cfg.grad_clip,
                target=train_cfg.target,
            )
            valid_loss, valid_token = self.valid(valid_cfg)

            # reduce loss to gpu 0
            training_info = torch.tensor(
                [epoch_loss, epoch_token, valid_loss, valid_token], device=self.device
            )

            dist.reduce(
                training_info,
                dst=0,
                op=dist.ReduceOp.SUM,
            )

            if self.device == 0:
                grad_norm = compute_grad_norm(self.model)
                epoch_loss, epoch_token, valid_loss, valid_token = training_info
                epoch_loss, valid_loss = (
                    float(epoch_loss) / epoch_token,
                    float(valid_loss) / valid_token,
                )

                wandb.log(
                    {
                        "train loss": epoch_loss,
                        "valid loss": valid_loss,
                        "train_tokens": epoch_token,
                        "valid_tokens": valid_token,
                        "grad_norm": grad_norm,
                    },
                    step=epoch,
                )

                if epoch % train_cfg.save_every == 0:
                    self.save_snapshot(epoch, best_loss)
                if valid_loss < best_loss:
                    self.save_model(epoch)
                    best_loss = valid_loss

    def valid(self, cfg: DictConfig):
        total_token = 0
        total_loss = 0.0

        self.model.eval()
        for i, obj in enumerate(self.valid_dataloader):
            batch = Batch(
                device=self.device,
                padding_idx=self.padding_idx,
                name=obj[1]["filename"],
                target=cfg.target,
                img=obj[0],
                structure=obj[1]["html_structure"],
                bbox = obj[1]["bbox"],
                bbox_len = obj[1]["bbox_len"]
            )
            box_weight = 10
            loss,loss_box, _ = self.batch_inference(batch)
            loss += loss_box * box_weight
            total_token += batch.ntoken_structure
            loss = loss.detach().cpu().data
            total_loss += loss * batch.ntoken_structure

            if i % 10 == 0:
                self.log.info(
                    printer(
                        self.device,
                        f"Valid: Step {i + 1}/{len(self.valid_dataloader)} | "
                        f"Loss {loss:.4f} ({total_loss / total_token:.4f})"
                        f"loss_box {(loss_box * box_weight):.4f}"  # 在这里添加 loss_box 变量
                    )
                )

        return total_loss, total_token

    def test(self, test_dataloader: DataLoader, cfg: DictConfig):
        import json
        json_file = open(str(self.device) + "box.json", "w")
        Mybox = []
        fie_name = []
        target = []
        tess = []
        FPSS = []
        for i, obj in enumerate(test_dataloader):
            start_time = time.time()
            batch = Batch(
                device=self.device,
                padding_idx=self.padding_idx,
                name=obj[1]["filename"],
                target=cfg.target,
                img=obj[0],
                structure=obj[1]["html_structure"],
                bbox = obj[1]["bbox"],
                bbox_len = obj[1]["bbox_len"],
                img_shape =  obj[1]["img_size"]
            )

            pred = self.greedy_decode(batch, cfg.max_seq_len)
            ######################   Mycode -- 输出 ##########################
            
            Mybox.extend(pred["structure_pred_box"])
            fie_name.extend(pred["filename"])
            target.extend(obj[1]['bbox'].cpu().numpy().tolist())
            end_time = time.time()
            print("推理时间:",end_time - start_time,"s")
            tess.append(end_time - start_time)
            FPSS.append(len(obj[0]) / (end_time - start_time))
            print("********平均推理时间*****:",sum(tess) / len(tess),"s")
            print("********FPS*****:",sum(FPSS) / len(FPSS))
            print()
            print()
            print()
            
            ######################   Mycode -- 输出 ##########################
            if i == 0:
                total_pred = pred
            else:
                for k, v in pred.items():
                    if isinstance(v, list):
                        total_pred[k].extend(v)
                    elif torch.is_tensor(v):
                        total_pred[k] = torch.cat((total_pred[k], v), dim=0)
                    else:
                        raise ValueError(
                            f"Unrecognized prediction type {type(v)} of {k}."
                        )

            if i % 10 == 0:
                self.log.info(
                    printer(
                        self.device,
                        f"Test: Step {i + 1}/{len(test_dataloader)}",
                    )
                )

        total_pred_list = [None for _ in range(dist.get_world_size())]
        dist.gather_object(
            total_pred, total_pred_list if dist.get_rank() == 0 else None, dst=0
        )

        if self.device == 0:
            for i, pred in enumerate(total_pred_list):
                pred = to_html_table(self.vocab_structure, pred)
                if i == 0:
                    total_pred = pred
                else:
                    total_pred.update(pred)

            self.log.info(
                printer(
                    self.device,
                    f"Converting {len(total_pred)} samples to html tables ...",
                )
            )

            with open(self.exp_dir / cfg.save_to, "w", encoding="utf-8") as f:
                json.dump(total_pred, f, indent=4)
        
        data = {
                "fie_name": fie_name,
                "Mybox": Mybox,
                "target": target
            }
        json.dump(data, json_file)
        print("JSON文件保存成功。")
        json_file.close()
        return total_pred

    def find_first_eos_token(self,tensor):
        tensor = tensor.cpu()
        mask = tensor == self.vocab_structure(["<eos>"])[0]
        mask = mask.to(torch.int32)
        indices = mask.argmax(dim=1) 
        indices[mask.sum(dim=1) == 0] = tensor.size(1) 
        return indices
    def find_value_positions(self,tensor):
        mask = tensor == self.vocab_structure(["[]"])[0]
        positions = torch.nonzero(mask, as_tuple=False)
        result = []
        for i in range(tensor.size(0)):  # 遍历每个序列
            row_positions = positions[positions[:, 0] == i][:, 1].tolist()
            result.append(row_positions)
        return result
    # 合并操作：剔除大于find_first_token_8中的坐标的值
    def filter_positions_by_first_token_8(self,first_token_eos_indices,positions):
    
        # 过滤每行值为32的位置：只保留小于或等于第一个8的位置
        filtered_positions = []
        for i, positions in enumerate(positions):
            first_token_eos_index = first_token_eos_indices[i]
            if first_token_eos_index == -1:
                filtered_positions.append([])
                continue
            # 只保留小于等于第一个8的位置
            filtered_positions.append([pos for pos in positions if pos <= first_token_eos_index])
        return filtered_positions
    def rescale_bbox(
        self,
        bbox,
        src: Tuple[int, int],
        tgt: Tuple[int, int]
    ):
        assert len(src) == len(tgt) == 2
        # 448尺度返回
        bbox = [i * src[0] for i in bbox]
        # resize到原来的尺度
        ratio = [tgt[0] / src[0], tgt[1] / src[1]] * 2
        bbox = [[int(torch.round(i * j)) for i, j in zip(entry, ratio)] for entry in bbox]
        #原来的尺度进行角度转换
        bbox = [convert_to_corners(box[0], box[1], box[2], box[3]) for box in bbox]
        return bbox
    
    # def greedy_decode(self, batch: Batch, max_seq_len: int) -> Dict[str, Tensor]:
    #     pred = dict(filename=batch.name, structure_gt=batch.structure_tgt)
    #     self.model.eval()
    #     with torch.no_grad():
    #         memory = self.model.module.encode(batch.img)

    #         N = memory.shape[0]
    #         structure_pred = (
    #             torch.tensor(self.vocab_structure(["<sos>"]), dtype=torch.int)
    #             .repeat(N, 1)
    #             .to(self.device)
    #         )

    #         for _ in range(max_seq_len - 1):
    #             causal_mask = subsequent_mask(structure_pred.shape[1]).to(self.device)
    #             s_out = self.model.module.decode_test(
    #                 memory = memory, tgt = structure_pred, tgt_mask=causal_mask, tgt_padding_mask=None,
    #             )
    #             prob = self.model.module.generator(s_out[:, -1])
    #             _, next_word = torch.max(prob, dim=-1)
    #             structure_pred = torch.cat(
    #                 [structure_pred, next_word.unsqueeze(1)], dim=1
    #             )
                
    #         pred["structure_pred"] = structure_pred
            
    #         #pred["structure_pred_box"] = box_structure_pred
            
    #         # 做Box回归
    #         eosToken = self.find_first_eos_token(structure_pred)
    #         position = self.find_value_positions(structure_pred)
    #         valid_position = self.filter_positions_by_first_token_8(eosToken,position)
            
    #         s_box_s = []
    #         batch.img_shape = torch.stack(batch.img_shape).T
    #         for i in range(len(valid_position)):
    #             # 差一个
    #             pos = np.array(valid_position[i]) - 1
    #             #s_box_s.append(s_out[i,pos])
    #             # 做box解码
    #             print()
    #             res_box = self.model.module.decode_test_box(memory[i].unsqueeze(0), s_out[i,pos].unsqueeze(0))
    #             #res_box = res_box.flatten()
    #             res_box_true = self.rescale_bbox(res_box[0],(448,448),batch.img_shape[i])
    #             s_box_s.append(res_box_true)

    #         pred["structure_pred_box"] = s_box_s
            

    #     return pred
    def greedy_decode(self, batch: Batch, max_seq_len: int) -> Dict[str, Tensor]:
        pred = dict(filename=batch.name, structure_gt=batch.structure_tgt)
        self.model.eval()
        with torch.no_grad():

            ##################################
            # ★ Encoder计时
            ##################################
            t_enc_start = time.time()
            memory = self.model.module.encode(batch.img)
            torch.cuda.synchronize()  # 如果用CUDA，确保计时准确
            t_enc_end = time.time()

            N = memory.shape[0]
            structure_pred = (
                torch.tensor(self.vocab_structure(["<sos>"]), dtype=torch.int)
                .repeat(N, 1)
                .to(self.device)
            )

            ##################################
            # ★ Decoder计时
            ##################################
            t_dec_start = time.time()

            for _ in range(max_seq_len - 1):
                causal_mask = subsequent_mask(structure_pred.shape[1]).to(self.device)
                s_out = self.model.module.decode_test(
                    memory=memory, 
                    tgt=structure_pred, 
                    tgt_mask=causal_mask, 
                    tgt_padding_mask=None
                )
                prob = self.model.module.generator(s_out[:, -1])
                _, next_word = torch.max(prob, dim=-1)
                structure_pred = torch.cat(
                    [structure_pred, next_word.unsqueeze(1)], dim=1
                )

            torch.cuda.synchronize()
            t_dec_end = time.time()

            pred["structure_pred"] = structure_pred

            # -------------后处理部分不改--------------
            eosToken = self.find_first_eos_token(structure_pred)
            position = self.find_value_positions(structure_pred)
            valid_position = self.filter_positions_by_first_token_8(eosToken, position)

            s_box_s = []
            batch.img_shape = torch.stack(batch.img_shape).T
            for i in range(len(valid_position)):

                pos = np.array(valid_position[i]) - 1
            
                res_box = self.model.module.decode_test_box(
                    memory[i].unsqueeze(0), 
                    s_out[i,pos].unsqueeze(0)
                )
                res_box_true = self.rescale_bbox(res_box[0], (448,448), batch.img_shape[i])
                s_box_s.append(res_box_true)

            pred["structure_pred_box"] = s_box_s

            ##################################
            # ★ 计算 FPS
            ##################################
            enc_time = t_enc_end - t_enc_start
            dec_time = t_dec_end - t_dec_start
            total_time = enc_time + dec_time

            enc_fps = N / enc_time
            dec_fps = N / dec_time
            total_fps = N / total_time

            print(f"\n🔥 Encoder FPS: {enc_fps:.2f}")
            print(f"🔥 Decoder FPS: {dec_fps:.2f}")
            print(f"🌟 Total FPS:   {total_fps:.2f}")

        return pred

    def save_model(self, epoch: int):
        filename = Path(self.exp_dir) / "model" / f"epoch{epoch}_model.pt"
        torch.save(self.model.module.state_dict(), filename)
        self.log.info(printer(self.device, f"Saving model to {filename}"))
        filename = Path(self.exp_dir) / "model" / f"best.pt"
        torch.save(self.model.module.state_dict(), filename)

    def load_model(self, path: Union[str, Path]):
        self.model.load_state_dict(torch.load(path))
        self.log.info(printer(self.device, f"Loading model from {path}"))

    def save_snapshot(self, epoch: int, best_loss: float):
        state_info = {
            "EPOCH": epoch + 1,
            "OPTIMIZER": self.optimizer.state_dict(),
            "LR_SCHEDULER": self.lr_scheduler.state_dict(),
            "MODEL": self.model.module.state_dict(),
            "LOSS": best_loss,
        }

        snapshot_path = Path(self.exp_dir) / "snapshot" / f"epoch{epoch}_snapshot.pt"
        torch.save(state_info, snapshot_path)

        self.log.info(printer(self.device, f"Saving snapshot to {snapshot_path}"))

    def load_snapshot(self, path: Path):
        self.log.info(printer(self.device, f"Loading snapshot from {path}"))
        snapshot = torch.load(path)
        assert SNAPSHOT_KEYS.issubset(snapshot.keys())
        return snapshot
