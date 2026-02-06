import sys
import os
sys.path.append("/rxhui/lxj/workspace/table_rec/temp/temp2/MyTestBug/tsr_SS2DBlock+HybridDecoder+companydata")
from Vmamba import SS2D
from mamba_ssm import Mamba
os.environ["CUDA_VISIBLE_DEVICES"] ="2"
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mymamba=Mamba(
        # This module uses roughly 3 * expand * d_model^2 parameters
        d_model=512, # Model dimension d_model
        d_state=16,  # SSM state expansion factor
        d_conv=4,    # Local convolution width
        expand=2,    # Block expansion factor
        ).to(device)
SS2DBlock=SS2D(d_model=512,forward_type="v0").to(device)
# x=torch.randn((32,28,28,512)).to(device)
x=torch.randn((32,784,512)).to(device)
y=mymamba(x)