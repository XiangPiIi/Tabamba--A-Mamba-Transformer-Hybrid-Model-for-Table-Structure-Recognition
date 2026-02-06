class TableParser(nn.Module):
    def __init__(self, encoder, table_decoder, box_decoder):
        super().__init__()
        self.encoder = encoder
        self.table_decoder = table_decoder
        self.box_decoder = box_decoder
    
    def forward(self, input_features, target_sequence=None):
        # Encoder阶段
        encoder_outputs = self.encoder(input_features)
        
        # 主Decoder生成表结构
        table_structure = []
        for step in range(max_seq_len):
            current_token = self.table_decoder(encoder_outputs, table_structure)
            table_structure.append(current_token)
            
            # 如果生成<td>，触发BoxDecoder
            if current_token == '<td>':
                box = self.box_decoder(encoder_outputs, table_structure)
                table_structure.append(box)
        
        return table_structure