
import numpy as np
from math import ceil

import torch
from openpyxl.styles.builtins import output
from torch import nn
from baselines.SemTTA.arch.DSTN import DSTEncoder
from baselines.SemTTA.arch.ConditionMLP import ConditionalMLP

class Main(nn.Module):
    #  ,**model_args
    def __init__(self, **model_args):
        super(Main, self).__init__()
        self.node_size = model_args["node_size"]
        self.input_len = model_args["input_len"]
        self.input_dim = model_args["input_dim"]
        self.output_len = model_args["output_len"]
        self.td_size = model_args["td_size"]
        self.dw_size = model_args["dw_size"]
        self.d_td = model_args["d_td"]
        self.d_dw = model_args["d_dw"]
        self.d_d = model_args["d_d"]
        self.d_spa = model_args["d_spa"]

        self.if_time_in_day = model_args["if_time_in_day"]
        self.if_day_in_week = model_args["if_day_in_week"]
        self.if_spatial = model_args["if_spatial"]
        self.num_layer = model_args["num_layer"]

        self.district_num = model_args["district"]
        self.district_dim = model_args["district_dim"]
        self.county_num = model_args['county']
        self.county_dim = model_args['county_dim']
        self.fwy_num = model_args['fwy']
        self.fwy_dim = model_args['fwy_dim']
        self.direction_num = model_args['direction']
        self.direction_dim = model_args['direction_dim']
        self.number_size = model_args['number_size']
        self.number_dim  = model_args['number_dim']

        # 2. 类别型元数据处理 (Categorical Metadata) 根据 District, County, Fwy, Type, Direction 的类别数量创建 Embedding
        if self.district_num != 1:
            self.district = nn.Parameter(torch.empty(self.district_num, self.district_dim))
            nn.init.xavier_uniform_(self.district)
        else:
            self.district = None
        if self.county_num != 1:
            self.county = nn.Parameter(torch.empty(self.county_num, self.county_dim))
            nn.init.xavier_uniform_(self.county)
        else:
            self.county = None
        if self.fwy_num != 1:
            self.fwy = nn.Parameter(torch.empty(self.fwy_num, self.fwy_dim))
            nn.init.xavier_uniform_(self.fwy)
        else:
            self.fwy = None
        if self.direction_num != 1:
            self.direction = nn.Parameter(torch.empty(self.direction_num, self.direction_dim))
            nn.init.xavier_uniform_(self.direction)
        else:
            self.direction = None

        # 3. 数值型元数据处理 (Lat, Lng, Lanes)
        self.num_projector = nn.Sequential(
            nn.Linear(self.number_size, self.number_dim),
            nn.LeakyReLU(),
            nn.Linear(self.number_dim, self.number_dim)
        )

        # temporal embeddings
        self.td_codebook = nn.Parameter(torch.empty(self.td_size, self.d_td))
        nn.init.xavier_uniform_(self.td_codebook)

        self.dw_codebook = nn.Parameter(torch.empty(self.dw_size, self.d_dw))
        nn.init.xavier_uniform_(self.dw_codebook)

        # spatial embeddings
        # if self.if_spatial:
        #     self.spa_codebook = nn.Parameter(torch.empty(self.node_size, self.d_spa))
        #     nn.init.xavier_uniform_(self.spa_codebook)
        # self.embedding = np.load("/data/home/guogm/Code/BasicTS-master/datasets/SD_Inductive_baseline/node_embeddings_st.npy")
        # self.embedding = torch.tensor(self.embedding, dtype=torch.float32)
        # self.spa_codebook = nn.Parameter(self.embedding, requires_grad=True)

        # Encoder
        self.data_embedding_layer = nn.Conv2d(in_channels=self.input_dim*self.input_len, out_channels=self.d_d, kernel_size=(1, 1), bias=True)
        self.hidden_dim = self.d_d + self.d_dw*int(self.if_day_in_week)*2 + self.d_td*int(self.if_time_in_day)*2

        self.spatial_encoder = nn.Sequential(
            *[ConditionalMLP(self.d_d+self.d_spa*int(self.if_spatial), self.d_d+self.d_spa*int(self.if_spatial), embed_dim=self.d_spa, meta_axis="S") for _ in range(self.num_layer)])

        self.temporal_encoder = nn.Sequential(
            *[ConditionalMLP(self.hidden_dim + self.d_spa * int(self.if_spatial), self.hidden_dim + self.d_spa * int(self.if_spatial), embed_dim=self.d_td + self.d_dw, meta_axis="T") for _ in range(self.num_layer)])  # +d_spa*int(self.if_spatial)

        self.data_encoder = nn.Sequential(
            *[ConditionalMLP(self.d_d, self.d_d) for _ in range(self.num_layer)]
        )

        self.st_encoder = nn.Sequential(
            *[ConditionalMLP(self.hidden_dim + self.d_spa * int(self.if_spatial), self.hidden_dim + self.d_spa * int(self.if_spatial), embed_dim=self.d_spa+self.d_td+self.d_dw, meta_axis="ST") for _ in range(self.num_layer)])

        self.projection1 = nn.Conv2d(in_channels=(self.hidden_dim+self.d_spa*int(self.if_spatial))+self.d_td+self.d_dw, out_channels=self.output_len, kernel_size=(1, 1), bias=True)
        self.text_proj = nn.Linear(384  , self.d_spa)  # 384 -> 128
        # self.text_proj = nn.Linear(d_spa, d_spa)

        # Residual
        self.residual = nn.Conv2d(in_channels=self.input_len, out_channels=self.output_len, kernel_size=(1, 1), bias=True)

    def forward(self, history_data: torch.Tensor, future_data: torch.Tensor, meta_cat, meta_num,  batch_seen: int, epoch: int, train: bool, **kwargs) -> torch.Tensor:
        """
        Args:   history_data (torch.Tensor): history data with shape [B, L, N, C]
        Returns:    torch.Tensor: prediction wit shape [B, L, N, C]
        """
        # prepare data
        input_data = history_data[..., range(self.input_dim)]

        batch_size, _, _, _ = input_data.shape

        # Temporal Embedding
        day_in_week_data = input_data[..., 2]  # B L N
        day_in_week_start_emb = self.dw_codebook[(day_in_week_data[:, 0, :]).type(torch.LongTensor)]  # B N D
        day_in_week_end_emb = self.dw_codebook[(day_in_week_data[:, -1, :]).type(torch.LongTensor)]  # B N D
        future_day_in_week_emb = day_in_week_end_emb.permute(0, 2, 1).unsqueeze(-1)

        time_in_day_data = input_data[..., 1]  # B L N
        time_in_day_start_emb = self.td_codebook[(time_in_day_data[:, 0, :] * self.td_size).type(
            torch.LongTensor)]  # 查询每一个Patch的第一个（当前时间点）的time-day-index 0-287  B N D
        time_in_day_end_emb = self.td_codebook[(time_in_day_data[:, -1, :] * self.td_size).type(
            torch.LongTensor)]  # 查询每一个Patch的最后一个（当前时间点）的time-day-index 0-287  B N D
        # 查询未来数据的最后一个时间点的time-day-index B D N 1
        future_time_in_day_emb = self.td_codebook[
            ((time_in_day_data[:, -1, :] * self.td_size + self.output_len) % self.td_size).type(
                torch.LongTensor)].permute(0, 2, 1).unsqueeze(-1)

        # Spatial Embedding
        # text_emb = self.text_proj(self.spa_codebook)

        valid_list = [
            (self.district_num, self.district, 0),
            (self.county_num,   self.county,   1),
            (self.fwy_num,      self.fwy,      2),
            (self.direction_num,self.direction, 4)
        ]
        valid_feats = [feat[meta_cat[..., i]] for num, feat, i in valid_list if num > 1]

        cat_feats = torch.cat(valid_feats, dim=-1).transpose(1, 2).unsqueeze(-1) if valid_feats else None
        # 处理数值型 (Numerical)
        num_feats = self.num_projector(meta_num).transpose(1,2).unsqueeze(-1)  # [B, D, N, 1]
        spatial_emb = torch.cat([cat_feats, num_feats], dim=1).squeeze(-1).permute(0, 2, 1)
        # spatial_emb = text_emb.unsqueeze(0).expand(batch_size, -1, -1)  # B N D
        # spatial_emb = self.spa_codebook.unsqueeze(0).expand(batch_size, -1, -1)  # B N D

        # time series embedding
        data_emb = self.data_embedding_layer(
            torch.concat((input_data[..., 0], input_data[..., 1], input_data[..., 2]), dim=1).unsqueeze(
                -1))  # B d_d N 1
        for i in range(self.num_layer):
            data_emb = self.data_encoder[i](data_emb)

        # spatial encoding
        hidden = torch.concat((data_emb, spatial_emb.unsqueeze(-1).permute(0, 2, 1, 3)), dim=1)
        for i in range(self.num_layer):
            # hidden = self.spatial_encoder[i](hidden, self.spa_codebook)  # B D N 1
            hidden = self.spatial_encoder[i](hidden, spatial_emb[0,...])  # B D N 1

        # temporal encoding
        hidden = torch.concat(
            (time_in_day_start_emb, day_in_week_start_emb, hidden.squeeze(-1).permute(0, 2, 1), time_in_day_end_emb,
             day_in_week_end_emb),
            dim=-1).permute(0, 2, 1).unsqueeze(-1)  # B D N 1
        tem_emb = torch.concat((time_in_day_end_emb[:, 0, :], day_in_week_end_emb[:, 0, :]), dim=-1)
        for i in range(self.num_layer):
            hidden = self.temporal_encoder[i](hidden, tem_emb)  # B D N 1

        # ST_encoder
        for i in range(self.num_layer):
            hidden = self.st_encoder[i](hidden,
                                        torch.concat((spatial_emb, time_in_day_end_emb, day_in_week_end_emb), dim=-1))

        hidden = torch.concat((hidden, future_time_in_day_emb, future_day_in_week_emb), dim=1)
        predict = self.projection1(hidden)

        # Residual
        output = predict + self.residual(input_data[...,0].unsqueeze(-1))

        return output



