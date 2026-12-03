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


class MultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        embed_dim = config.hidden_size
        num_attention_heads = config.num_attention_heads
        attention_head_dim = embed_dim // num_attention_heads
        self.heads = nn.ModuleList([AttentionHead(embed_dim, attention_head_dim) for _ in range(num_attention_heads)])
        self.output_linear = nn.Linear(embed_dim, embed_dim)

    def forward(self, hidden_state):
        x = torch.cat([h(hidden_state) for h in self.heads], dim=-1)
        x = self.output_linear(x)
        return x


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.linear2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        

    def forward(self, attn_outputs):
        x = self.linear1(attn_outputs)
        x = self.gelu(x)
        x = self.linear2(x)
        x = self.dropout(x)
        return x


if __name__ == "__main__":
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    multi_head_attention = MultiHeadAttention(config).to(device)
    multi_head_attention_output = multi_head_attention(inputs_embeds)

    print(f"the output is: {multi_head_attention_output} and its size is {multi_head_attention_output.size()}")

    feed_forward_network = FeedForward(config).to(device)
    feed_forward_network_output = feed_forward_network(multi_head_attention_output)

    print(f"the output is: {feed_forward_network_output} and its size is {feed_forward_network_output.size()}")
