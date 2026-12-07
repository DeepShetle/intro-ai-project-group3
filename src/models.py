"""
src/models.py – TV2: Kiến trúc TinyMDM & TinyARM (Pre-LN) & Loss Functions
===========================================================================
Hỗ trợ mặc định Sudoku 9x9 (vocab_size=10, seq_len=81) và tương thích ngược 6x6.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyMDM(nn.Module):
    """Mô hình Masked Diffusion dùng Bidirectional Self-Attention (Pre-LN)."""

    def __init__(
        self,
        vocab_size: int = 10,
        seq_len: int = 81,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, seq_len, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x_t: torch.Tensor) -> torch.Tensor:
        # x_t: (Batch, L) chứa 0..N (0 là [MASK]) -> logits: (Batch, L, vocab_size)
        batch_size, length = x_t.size()
        h = self.token_embedding(x_t) + self.pos_embedding[:, :length, :]
        h = self.transformer(h)
        h = self.final_norm(h)
        return self.head(h)


class TinyARM(nn.Module):
    """Mô hình Autoregressive (Causal Left-to-Right, Pre-LN) cho Sudoku.
    Nhận chuỗi ghép [quiz, partial_solution] độ dài T <= 2 * seq_len (162 cho 9x9)
    để nhìn toàn bộ đề bài quiz trước khi sinh lời giải từ trái sang phải.
    """

    def __init__(
        self,
        vocab_size: int = 10,
        seq_len: int = 81,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, 2 * seq_len, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (Batch, T) với T <= 2 * seq_len -> logits: (Batch, T, vocab_size)
        batch_size, length = x.size()
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            length, device=x.device
        )
        h = self.token_embedding(x) + self.pos_embedding[:, :length, :]
        h = self.transformer(h, mask=causal_mask, is_causal=True)
        h = self.final_norm(h)
        return self.head(h)


def compute_mdm_loss(
    logits: torch.Tensor, x_0: torch.Tensor, x_t: torch.Tensor
) -> torch.Tensor:
    """Tính Cross-Entropy chỉ trên các vị trí bị che (x_t == 0) và chặn token [MASK]."""
    masked_pos = (x_t == 0)
    if masked_pos.sum() == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)
    logits = logits.clone()
    logits[:, :, 0] = -1e9
    return F.cross_entropy(logits[masked_pos], x_0[masked_pos])


def compute_arm_loss(
    model: TinyARM, quizzes: torch.Tensor, solutions: torch.Tensor
) -> torch.Tensor:
    """Tính Cross-Entropy cho TinyARM trên chuỗi ghép [quiz, solution].
    Đặt quiz (seq_len token) làm prefix không tính loss, chỉ tính loss trên
    seq_len token của solution (nhãn dịch phải 1 bước) và chặn token [MASK]=0.
    """
    seq_len = quizzes.size(1)
    full_seq = torch.cat([quizzes, solutions], dim=1)  # (B, 2 * L)
    x_in = full_seq[:, :-1]  # (B, 2 * L - 1)
    logits = model(x_in)  # (B, 2 * L - 1, vocab_size)
    pred_logits = logits[:, seq_len - 1 :, :].clone()  # (B, L, vocab_size)
    pred_logits[:, :, 0] = -1e9
    return F.cross_entropy(
        pred_logits.reshape(-1, pred_logits.size(-1)),
        solutions.reshape(-1),
    )


def load_pretrained_mdm(
    ckpt_path: str,
    device: str = "cpu",
    vocab_size: int = 10,
    seq_len: int = 81,
) -> TinyMDM:
    """Hàm tiện ích nạp checkpoint TinyMDM cho TV3 và TV5."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        v_size = ckpt.get("vocab_size", vocab_size)
        s_len = ckpt.get("seq_len", seq_len)
        d_model = ckpt.get("d_model", 256)
        nhead = ckpt.get("nhead", 8)
        num_layers = ckpt.get("num_layers", 6)
        dim_ff = ckpt.get("dim_feedforward", 1024)
        state_dict = ckpt["model_state_dict"]
    else:
        v_size, s_len = vocab_size, seq_len
        d_model, nhead, num_layers, dim_ff = 256, 8, 6, 1024
        state_dict = ckpt

    model = TinyMDM(
        vocab_size=v_size,
        seq_len=s_len,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_ff,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_pretrained_arm(
    ckpt_path: str,
    device: str = "cpu",
    vocab_size: int = 10,
    seq_len: int = 81,
) -> TinyARM:
    """Hàm tiện ích nạp checkpoint TinyARM cho TV3 và TV5."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        v_size = ckpt.get("vocab_size", vocab_size)
        s_len = ckpt.get("seq_len", seq_len)
        d_model = ckpt.get("d_model", 256)
        nhead = ckpt.get("nhead", 8)
        num_layers = ckpt.get("num_layers", 6)
        dim_ff = ckpt.get("dim_feedforward", 1024)
        state_dict = ckpt["model_state_dict"]
    else:
        v_size, s_len = vocab_size, seq_len
        d_model, nhead, num_layers, dim_ff = 256, 8, 6, 1024
        state_dict = ckpt

    model = TinyARM(
        vocab_size=v_size,
        seq_len=s_len,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_ff,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model