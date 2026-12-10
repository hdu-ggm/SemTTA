from sentence_transformers import SentenceTransformer
import pandas as pd
import numpy as np
from transformers import BertTokenizer, BertModel
from transformers import GPT2Tokenizer, GPT2Model
import time
import re
import torch
# import os
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 1. 加载节点描述
df = pd.read_csv("/home/ggm/Code/BasicTS/datasets/CA/station_descriptions_pois.csv")  # 包含 'description' 列

# 2. 加载模型（推荐先用小模型测试）
model = SentenceTransformer('/home/ggm/Code/BasicTS/offline_models/all-MiniLM-L6-v2')  # 也可以换成 'all-mpnet-base-v2'

# 3. 生成嵌入
start_time = time.time()
embeddings = model.encode(df["description"].tolist(), show_progress_bar=True)
end_time = time.time()
total_time = end_time - start_time
print("Original embeddings shape:", embeddings.shape)
print(f"Total embedding time: {total_time:.4f} seconds")

seed = 2027
rng = np.random.default_rng(seed)
perm = rng.permutation(embeddings.shape[0])

embeddings_shuffled = embeddings[perm]

print("Permutation seed:", seed)
print("First 10 permutation indices:", perm[:10])

# 4. 保存嵌入
np.save(
    "/home/ggm/Code/BasicTS/datasets/CA/node_embeddings_shuffled_seed2027.npy",
    embeddings_shuffled
)

