from math import sqrt

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoTokenizer


def scaled_dot_product_attention(query, key, value):
    dim_k = key.size(dim=-1)
    attention_scores = torch.bmm(query, key.transpose(1, 2)) / sqrt(dim_k)
    attention_weights = F.softmax(attention_scores, dim=-1)
    attention_outputs = torch.bmm(attention_weights, value)
    return attention_outputs


class AttentionHead(nn.Module):
    def __init__(self, embed_dim, attention_head_dim):
        super().__init__()
        self.q = nn.Linear(embed_dim, attention_head_dim)
        self.k = nn.Linear(embed_dim, attention_head_dim)
        self.v = nn.Linear(embed_dim, attention_head_dim)

    def forward(self, hidden_state):
        attn_outputs = scaled_dot_product_attention(
            self.q(hidden_state), self.k(hidden_state), self.v(hidden_state)
        )
        return attn_outputs


if __name__ == "__main__":
    # device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model_ckpt = "bert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_ckpt)
    config = AutoConfig.from_pretrained(model_ckpt)

    text = ["time flies like an arrow", "cat sat on the mat"]
    inputs = tokenizer(
        text, return_tensors="pt", add_special_tokens=False, padding=True
    ).to(device)
    print(f"Input encodings are: {inputs.input_ids}")

    print(f"the vocabulary size is: {config.vocab_size}")
    print(f"the hidden size is: {config.hidden_size}")

    token_emb = nn.Embedding(config.vocab_size, config.hidden_size).to(device)
    inputs_embeds = token_emb(inputs.input_ids)
    print(f"the input embedding size is: {inputs_embeds.size()}")

    attention_head = AttentionHead(768, 64).to(device)
    attention_head(inputs_embeds)

    print("this is just for debugging")
