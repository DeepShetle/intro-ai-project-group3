"""
src/visualizer.py – TV5: Trực quan hóa quá trình giải Sudoku (4×4, 6×6, 9×9)
=============================================================================
Cung cấp:
  - render_board_html           : Xuất 1 bảng Sudoku dạng HTML/CSS có tô màu & metadata.
  - render_side_by_side_html    : Đặt 2 bảng Sudoku cạnh nhau (Flexbox) kèm Legend chung.
  - render_step_history         : Phát lại từng bước mở ô của 1 thuật toán (tương thích ngược 6×6).
  - render_side_by_side_history : Phát lại song song 2 lịch sử giải (ví dụ CSP MRV vs MDM Margin).

Kích thước khối con được suy ra từ ``n_size`` (9 → 3×3, 6 → 2×3, 4 → 2×2), không hardcode.
"""

from __future__ import annotations

import html as _html
import math
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Hằng số hiển thị
# ---------------------------------------------------------------------------
BOX_DIMS: Dict[int, Tuple[int, int]] = {
    4: (2, 2),  # 4×4 : khối 2×2
    6: (2, 3),  # 6×6 : khối 2×3
    9: (3, 3),  # 9×9 : khối 3×3
}
MARGIN_THRESHOLD = 0.5
THICK_BORDER = "2.5px solid #1e293b"
THIN_BORDER = "1px solid #cbd5e1"

DEFAULT_LEFT_TITLE = "CSP — MRV + Forward Checking"
DEFAULT_RIGHT_TITLE = "MDM — Top Probability Margin"


# ---------------------------------------------------------------------------
# Hàm hỗ trợ
# ---------------------------------------------------------------------------

def _get_box_dims(n_size: int) -> Tuple[int, int]:
    """Trả về kích thước khối con (box_r, box_c) theo ``n_size``.

    9 → (3, 3), 6 → (2, 3), 4 → (2, 2). Với kích thước khác: chọn box_r là ước
    lớn nhất ≤ √n_size (ví dụ 8 → (2, 4), 16 → (4, 4)).
    """
    if n_size in BOX_DIMS:
        return BOX_DIMS[n_size]
    box_r = 1
    for d in range(1, int(math.isqrt(max(1, n_size))) + 1):
        if n_size % d == 0:
            box_r = d
    return box_r, max(1, n_size // box_r)


def _is_ipython_notebook() -> bool:
    """Kiểm tra có đang chạy trong Jupyter / Google Colab hay không."""
    try:
        from IPython import get_ipython  # type: ignore

        ip = get_ipython()
        if ip is None:
            return False
        shell_name = ip.__class__.__name__
        return shell_name in ("ZMQInteractiveShell", "Shell") or hasattr(ip, "kernel")
    except Exception:
        return False


def _safe_print(text: str) -> None:
    """In ra terminal, không vỡ khi console không hỗ trợ Unicode (vd. cp1252)."""
    try:
        print(text)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(text.encode(enc, errors="replace").decode(enc, errors="replace"))


def _to_float(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _mean_finite(values: List[float]) -> Optional[float]:
    """Trung bình các giá trị hữu hạn; ``None`` nếu rỗng (tránh 'Mean of empty slice')."""
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return None
    return float(sum(finite) / len(finite))


def _format_coords(unmasked_indices: List[int], n_size: int, max_items: int = 3) -> str:
    """Định dạng danh sách chỉ số 1D thành chuỗi tọa độ ``(r, c)`` (rút gọn nếu dài)."""
    if not unmasked_indices:
        return "—"
    coords = [f"({i // n_size}, {i % n_size})" for i in unmasked_indices]
    if len(coords) <= max_items:
        return ", ".join(coords)
    return f"{', '.join(coords[:max_items])} (+{len(coords) - max_items})"


def _make_empty_step_item(quiz_1d: np.ndarray) -> Dict:
    """Step_item mặc định an toàn (chưa mở ô nào) khi history rỗng hoặc ``None``."""
    return {
        "step": 0,
        "unmasked_indices": [],
        "values": [],
        "margins": [],
        "board_state": np.asarray(quiz_1d, dtype=np.int64).copy(),
    }


def _find_violations(board: np.ndarray, quiz_arr: np.ndarray, n_size: int) -> set:
    """Chỉ số các ô KHÔNG phải đề bài bị trùng số trong cùng hàng / cột / khối con.

    Ô đề bài không bao giờ bị đánh dấu (đề gốc mặc định đúng); ô điền vào trùng với
    đề bài hoặc trùng với một ô điền khác đều bị đánh dấu. Ô ``0`` bị bỏ qua.
    """
    box_r, box_c = _get_box_dims(n_size)
    groups: List[List[int]] = []
    for i in range(n_size):
        groups.append([i * n_size + c for c in range(n_size)])  # hàng
        groups.append([r * n_size + i for r in range(n_size)])  # cột
    for br in range(0, n_size, box_r):
        for bc in range(0, n_size, box_c):
            groups.append([
                (br + dr) * n_size + (bc + dc) for dr in range(box_r) for dc in range(box_c)
            ])

    bad: set = set()
    for cells in groups:
        seen: Dict[int, List[int]] = {}
        for idx in cells:
            v = int(board[idx])
            if v != 0:
                seen.setdefault(v, []).append(idx)
        for dup in seen.values():
            if len(dup) > 1:
                bad.update(i for i in dup if quiz_arr[i] == 0)
    return bad


def _parse_step_item(quiz_arr: np.ndarray, step_item: Optional[dict], n_size: int) -> Dict:
    """Chuẩn hóa step_item và tính sẵn các chỉ số metadata dùng chung (HTML & terminal)."""
    seq_len = n_size * n_size
    if quiz_arr.shape != (seq_len,):
        raise ValueError(
            f"quiz_1d có shape {quiz_arr.shape}, không khớp n_size={n_size} (kỳ vọng ({seq_len},))."
        )

    item = step_item if step_item is not None else _make_empty_step_item(quiz_arr)
    board_raw = item.get("board_state")
    board = quiz_arr.copy() if board_raw is None else np.asarray(board_raw, dtype=np.int64).reshape(-1)
    if board.shape != (seq_len,):
        raise ValueError(f"board_state có shape {board.shape}, kỳ vọng ({seq_len},).")

    indices = [int(i) for i in (item.get("unmasked_indices") or [])]
    margins = [_to_float(m) for m in (item.get("margins") or [])]
    margin_map = {idx: m for idx, m in zip(indices, margins)}

    total_masks = int(np.sum(quiz_arr == 0))
    opened = int(np.sum((quiz_arr == 0) & (board != 0)))
    remaining = int(np.sum(board == 0))
    return {
        "board": board,
        "indices": indices,
        "index_set": set(indices),
        "margin_map": margin_map,
        "avg_margin": _mean_finite(margins),
        "step": int(item.get("step", 0) or 0),
        "total_masks": total_masks,
        "opened": opened,
        "remaining": remaining,
        "pct": (opened / total_masks * 100.0) if total_masks > 0 else 100.0,
    }


# ---------------------------------------------------------------------------
# CSS dùng chung
# ---------------------------------------------------------------------------

def _build_shared_css() -> str:
    """Khối CSS dùng chung cho bảng đơn và chế độ chiếu song song."""
    return """<style>
.sdk-sbs-wrap { font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; max-width: 100%; margin: 8px auto; }
.sdk-sbs-row { display: flex; gap: 20px; justify-content: center; align-items: flex-start; flex-wrap: wrap; }
.sdk-container {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    display: inline-flex; flex-direction: column;
    width: min-content; min-width: 270px; max-width: 100%;
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 10px 12px; margin: 4px; box-sizing: border-box;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
}
.sdk-title-bar {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap;
    gap: 6px; margin-bottom: 6px; padding-bottom: 5px; border-bottom: 1px solid #e2e8f0;
}
.sdk-title-text { font-size: 13.5px; font-weight: 700; color: #0f172a; line-height: 1.3; }
.sdk-badge {
    display: inline-block; border-radius: 999px; padding: 1px 8px;
    font-size: 11px; font-weight: 700; white-space: nowrap;
}
.sdk-badge-done { background: #dcfce7; color: #15803d; border: 1px solid #86efac; }
.sdk-badge-empty { background: #f1f5f9; color: #475569; border: 1px solid #cbd5e1; }
.sdk-status {
    background: #1e293b; color: #f8fafc; padding: 6px 9px; border-radius: 6px; margin-bottom: 8px;
    display: flex; flex-wrap: wrap; gap: 6px 12px;
}
.sdk-stat-item { display: flex; flex-direction: column; line-height: 1.25; }
.sdk-stat-wide { flex-basis: 100%; }
.sdk-status .lbl { color: #94a3b8; font-size: 10px; text-transform: uppercase; letter-spacing: 0.3px; white-space: nowrap; }
.sdk-status .val { font-weight: 700; font-size: 12.5px; color: #f8fafc; white-space: nowrap; }
.sdk-status .sdk-stat-wide .val { white-space: normal; font-family: Consolas, monospace; font-size: 11.5px; }
.sdk-grid-holder { display: flex; justify-content: center; overflow-x: auto; }
.sdk-grid { border-collapse: collapse; border: 2.5px solid #1e293b; background: #ffffff; margin: 0 auto; }
.sdk-cell {
    text-align: center; vertical-align: middle; border: 1px solid #cbd5e1;
    box-sizing: border-box; user-select: none; line-height: 1; padding: 0;
}
.sdk-cell-4 { width: 44px; height: 44px; min-width: 44px; font-size: 19px; }
.sdk-cell-6 { width: 40px; height: 40px; min-width: 40px; font-size: 17px; }
.sdk-cell-9 { width: 32px; height: 32px; min-width: 32px; font-size: 14.5px; }
.c-given { background-color: #eff6ff; color: #1e3a8a; font-weight: 700; }
.c-new-hi { background-color: #bbf7d0; color: #14532d; font-weight: 800; box-shadow: inset 0 0 0 2px #16a34a; }
.c-new-lo { background-color: #fed7aa; color: #9a3412; font-weight: 800; box-shadow: inset 0 0 0 2px #ea580c; }
.c-prev { background-color: #ffffff; color: #0f172a; font-weight: 600; }
.c-mask { background-color: #fcfdfe; color: #cbd5e1; font-weight: 400; }
.c-viol { background-color: #fee2e2; color: #991b1b; font-weight: 700; }
.c-viol-ring { box-shadow: inset 0 0 0 2.5px #dc2626; }
.sdk-footer { margin-top: 8px; }
.sdk-prog-track { background: #e2e8f0; border-radius: 999px; height: 6px; overflow: hidden; }
.sdk-prog-fill { background: linear-gradient(90deg, #2563eb, #16a34a); height: 6px; border-radius: 999px; }
.sdk-prog-meta {
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 4px 8px;
    font-size: 11.5px; color: #475569; margin-top: 4px;
}
.sdk-legend {
    display: flex; flex-wrap: wrap; justify-content: center; align-items: center; gap: 8px 16px;
    margin: 12px auto 0; padding: 8px 14px; max-width: 760px;
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; font-size: 12px; color: #334155;
}
.sdk-legend-item { display: inline-flex; align-items: center; gap: 6px; }
.sdk-swatch {
    display: inline-flex; align-items: center; justify-content: center; width: 18px; height: 18px;
    border-radius: 4px; font-size: 11px; font-weight: 700; box-sizing: border-box;
}
</style>"""


# ---------------------------------------------------------------------------
# Thẻ HTML của 1 bảng (không kèm <style>)
# ---------------------------------------------------------------------------

def _render_board_card_html(
    quiz_1d: np.ndarray,
    step_item: Optional[dict],
    n_size: int = 9,
    title: Optional[str] = None,
    is_finished: bool = False,
    highlight_violations: bool = False,
) -> str:
    """Render thẻ HTML của 1 bảng Sudoku kèm thanh tiêu đề, metadata và tiến độ."""
    quiz_arr = np.asarray(quiz_1d, dtype=np.int64).reshape(-1)
    no_data = step_item is None
    info = _parse_step_item(quiz_arr, step_item, n_size)
    board = info["board"]
    box_r, box_c = _get_box_dims(n_size)

    # Ô vừa mở chỉ được highlight khi bảng chưa ở trạng thái "đã hoàn tất".
    highlight_set = set() if is_finished else info["index_set"]
    viol_set = _find_violations(board, quiz_arr, n_size) if highlight_violations else set()
    show_done = bool(is_finished) or (not no_data and info["remaining"] == 0)

    size_cls = "sdk-cell-4" if n_size <= 4 else ("sdk-cell-6" if n_size <= 6 else "sdk-cell-9")

    # --- Thanh tiêu đề + huy hiệu ---
    header_html = ""
    if title is not None or show_done or no_data:
        safe_title = _html.escape(title) if title else f"Sudoku {n_size}&times;{n_size}"
        if no_data:
            badge = '<span class="sdk-badge sdk-badge-empty">Chưa có lịch sử</span>'
        elif show_done:
            badge = '<span class="sdk-badge sdk-badge-done">&#9989; Đã hoàn tất</span>'
        else:
            badge = ""
        header_html = (
            '<div class="sdk-title-bar">'
            f'<span class="sdk-title-text">{safe_title}</span>{badge}</div>'
        )

    # --- Thanh metadata ---
    num_new = 0 if is_finished else len(info["indices"])
    coords_str = "—" if is_finished else _format_coords(info["indices"], n_size)
    avg = None if is_finished else info["avg_margin"]
    if avg is None:
        margin_text, margin_color = "—", "#94a3b8"
    else:
        margin_text = f"{avg:.3f}"
        margin_color = "#4ade80" if avg >= MARGIN_THRESHOLD else "#fb923c"

    def _stat(label: str, value: str, extra_cls: str = "", style: str = "") -> str:
        style_attr = f' style="{style}"' if style else ""
        return (
            f'<div class="sdk-stat-item {extra_cls}"><span class="lbl">{label}</span>'
            f'<span class="val"{style_attr}>{value}</span></div>'
        )

    status_html = (
        '<div class="sdk-status">'
        + _stat("Bước hiện tại", f"#{info['step']}")
        + _stat("Số ô vừa mở", str(num_new))
        + _stat("Margin TB bước này", margin_text, style=f"color:{margin_color}")
        + _stat("Tiến độ điền", f"{info['opened']}/{info['total_masks']}")
        + (
            _stat("Ô vi phạm", str(len(viol_set)), style=f"color:{'#f87171' if viol_set else '#4ade80'}")
            if highlight_violations
            else ""
        )
        + _stat("Tọa độ vừa mở (r, c)", _html.escape(coords_str), extra_cls="sdk-stat-wide")
        + "</div>"
    )

    # --- Lưới n_size × n_size ---
    rows: List[str] = []
    for r in range(n_size):
        cells: List[str] = []
        for c in range(n_size):
            idx = r * n_size + c
            val = int(board[idx])
            if quiz_arr[idx] != 0:
                cls, txt = "c-given", str(int(quiz_arr[idx]))
            elif idx in highlight_set:
                m = info["margin_map"].get(idx, float("nan"))
                cls = "c-new-hi" if (math.isfinite(m) and m >= MARGIN_THRESHOLD) else "c-new-lo"
                if idx in viol_set:
                    cls += " c-viol-ring"
                txt = str(val) if val != 0 else "?"
            elif idx in viol_set:
                cls, txt = "c-viol", str(val)
            elif val != 0:
                cls, txt = "c-prev", str(val)
            else:
                cls, txt = "c-mask", "&middot;"

            bdr: List[str] = []
            if r > 0 and r % box_r == 0:
                bdr.append(f"border-top:{THICK_BORDER}")
            if c > 0 and c % box_c == 0:
                bdr.append(f"border-left:{THICK_BORDER}")
            style_attr = f' style="{";".join(bdr)}"' if bdr else ""
            cells.append(f'<td class="sdk-cell {size_cls} {cls}"{style_attr}>{txt}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")

    grid_html = (
        '<div class="sdk-grid-holder"><table class="sdk-grid"><tbody>'
        + "".join(rows)
        + "</tbody></table></div>"
    )

    # --- Thanh tiến độ ---
    footer_html = (
        '<div class="sdk-footer"><div class="sdk-prog-track">'
        f'<div class="sdk-prog-fill" style="width:{info["pct"]:.1f}%"></div></div>'
        '<div class="sdk-prog-meta">'
        f"<span>Đã mở: <strong>{info['opened']}/{info['total_masks']}</strong> ô trống ({info['pct']:.0f}%)</span>"
        f"<span>Còn trống: {info['remaining']}</span>"
        "</div></div>"
    )

    return '<div class="sdk-container">' + header_html + status_html + grid_html + footer_html + "</div>"


# ---------------------------------------------------------------------------
# 1. render_board_html
# ---------------------------------------------------------------------------

def render_board_html(
    quiz_1d: np.ndarray,
    step_item: dict,
    n_size: int = 9,
    title: Optional[str] = None,
    is_finished: bool = False,
    highlight_violations: bool = False,
) -> str:
    """Xuất bảng Sudoku dạng lưới HTML/CSS có kẻ khung khối con và tô màu.

    Khối con tự động theo ``n_size``: 9×9 → 3×3, 6×6 → 2×3, 4×4 → 2×2.

    Quy tắc tô màu
    --------------
    * **Đề bài** (``quiz_1d[idx] != 0``): nền ``#eff6ff``, chữ xanh đậm ``#1e3a8a``.
    * **Mở mới, margin ≥ 0.5**: nền ``#bbf7d0``, chữ ``#14532d`` (viền nổi bật).
    * **Mở mới, margin < 0.5**: nền ``#fed7aa``, chữ ``#9a3412`` (viền nổi bật).
    * **Đã mở ở bước trước**: nền trắng ``#ffffff``, chữ ``#0f172a``.
    * **Đang [MASK]** (``0``): nền trắng, dấu chấm mờ ``·``.
    * **Vi phạm ràng buộc** (khi ``highlight_violations=True``): ô điền bị trùng số trong
      hàng / cột / khối → nền đỏ nhạt ``#fee2e2``; nếu là ô vừa mở thì thêm viền đỏ.

    Parameters
    ----------
    quiz_1d : np.ndarray, shape (L,), dtype int64
        Bảng đề gốc (0 = [MASK]).
    step_item : dict | None
        Phần tử ``step_history`` (5 khóa Data Contract). ``None`` → hiển thị bảng đề.
    n_size : int
        Kích thước bảng (4, 6, 9; mặc định 9).
    title : str | None
        Tiêu đề phía trên bảng (tùy chọn).
    is_finished : bool
        ``True`` → hiện huy hiệu ``✅ Đã hoàn tất`` và tắt highlight ô vừa mở.
    highlight_violations : bool
        ``True`` → tô đỏ nhạt các ô điền vi phạm luật Sudoku (mặc định tắt).

    Returns
    -------
    html : str
    """
    card = _render_board_card_html(
        quiz_1d, step_item, n_size=n_size, title=title,
        is_finished=is_finished, highlight_violations=highlight_violations,
    )
    return _build_shared_css() + card


# ---------------------------------------------------------------------------
# 2. render_side_by_side_html
# ---------------------------------------------------------------------------

def _build_legend_html(show_violations: bool = False) -> str:
    """Thanh chú giải màu dùng chung phía dưới 2 bảng."""
    items = [
        ("background:#eff6ff;color:#1e3a8a;border:1px solid #93c5fd;", "9", "Đề bài (Xanh đậm)"),
        ("background:#bbf7d0;color:#14532d;border:2px solid #16a34a;", "5",
         "Mở mới: Margin cao &ge; 0.5 / 1 ứng viên (Xanh lá)"),
        ("background:#fed7aa;color:#9a3412;border:2px solid #ea580c;", "3",
         "Mở mới: Margin thấp &lt; 0.5 / &gt;1 ứng viên (Cam)"),
        ("background:#ffffff;color:#0f172a;border:1px solid #cbd5e1;", "7", "Đã mở trước đó (Trắng)"),
        ("background:#fcfdfe;color:#94a3b8;border:1px solid #cbd5e1;", "&middot;", "Đang [MASK] (&middot;)"),
    ]
    if show_violations:
        items.append(("background:#fee2e2;color:#991b1b;border:2px solid #dc2626;", "4",
                      "Vi phạm ràng buộc (Đỏ nhạt)"))
    parts = [
        f'<span class="sdk-legend-item"><span class="sdk-swatch" style="{style}">{sym}</span>'
        f"<span>{label}</span></span>"
        for style, sym, label in items
    ]
    return '<div class="sdk-legend">' + "".join(parts) + "</div>"


def render_side_by_side_html(
    quiz_1d: np.ndarray,
    left_step_item: Optional[dict],
    right_step_item: Optional[dict],
    n_size: int = 9,
    left_title: str = DEFAULT_LEFT_TITLE,
    right_title: str = DEFAULT_RIGHT_TITLE,
    left_finished: bool = False,
    right_finished: bool = False,
    *,
    step_idx: Optional[int] = None,
    title_left: Optional[str] = None,
    title_right: Optional[str] = None,
    highlight_violations: bool = False,
) -> str:
    """Đặt 2 bảng Sudoku cạnh nhau (CSS Flexbox) + Legend chung để đối sánh thứ tự mở ô.

    Hỗ trợ 2 cách gọi:

    * **Theo step_item** (mặc định)::

        render_side_by_side_html(quiz, left_item, right_item, n_size=9,
                                 left_finished=False, right_finished=True)

    * **Theo history + step_idx** (dùng cho Step Slider, theo CONTEXT_TV5)::

        render_side_by_side_html(quiz, hist_left, hist_right, step_idx=k,
                                 title_left="MDM - Random", title_right="MDM - Margin", n_size=9)

      Khi 2 tham số thứ 2–3 là ``list``, hàm tự lấy bước ``step_idx`` (0-based) của mỗi
      bên. Bên nào có ít bước hơn ``step_idx + 1`` sẽ giữ bước cuối kèm ``✅ Đã hoàn tất``.
      ``step_idx=None`` → bước cuối cùng (``max(len) - 1``).

    Parameters
    ----------
    quiz_1d : np.ndarray, shape (L,)
        Bảng đề gốc (0 = [MASK]).
    left_step_item, right_step_item : dict | None | list[dict]
        Step_item hiện tại của mỗi bên (``None`` → chưa có lịch sử), hoặc cả ``step_history``.
    n_size : int
        Kích thước bảng (mặc định 9).
    left_title, right_title : str
        Tiêu đề 2 bảng (``title_left`` / ``title_right`` là tên gọi tương đương theo CONTEXT_TV5).
    left_finished, right_finished : bool
        ``True`` khi bên đó đã kết thúc: giữ trạng thái, tắt highlight, gắn ``✅ Đã hoàn tất``.
    step_idx : int | None
        Chỉ số bước (0-based) khi truyền history. Không dùng được với step_item.
    highlight_violations : bool
        ``True`` → tô đỏ nhạt các ô điền vi phạm luật Sudoku và thêm mục Legend tương ứng.

    Returns
    -------
    html : str
    """
    if title_left is not None:
        left_title = title_left
    if title_right is not None:
        right_title = title_right

    left_is_hist = isinstance(left_step_item, (list, tuple))
    right_is_hist = isinstance(right_step_item, (list, tuple))
    if left_is_hist != right_is_hist:
        raise TypeError(
            "Hai bên phải cùng kiểu: cả hai là step_item (dict/None) hoặc cả hai là history (list)."
        )
    if left_is_hist:
        hist_l, hist_r = list(left_step_item), list(right_step_item)
        idx = max(len(hist_l), len(hist_r)) - 1 if step_idx is None else int(step_idx)
        idx = max(idx, 0)
        left_step_item, l_done = _frame_side(hist_l, idx)
        right_step_item, r_done = _frame_side(hist_r, idx)
        left_finished = left_finished or l_done
        right_finished = right_finished or r_done
    elif step_idx is not None:
        raise TypeError("step_idx chỉ dùng khi truyền history (list), không dùng với step_item.")

    left_card = _render_board_card_html(
        quiz_1d, left_step_item, n_size=n_size, title=left_title,
        is_finished=left_finished, highlight_violations=highlight_violations,
    )
    right_card = _render_board_card_html(
        quiz_1d, right_step_item, n_size=n_size, title=right_title,
        is_finished=right_finished, highlight_violations=highlight_violations,
    )
    return (
        _build_shared_css()
        + '<div class="sdk-sbs-wrap">'
        + '<div class="sdk-sbs-row" style="display: flex; gap: 20px; justify-content: center; '
        + 'align-items: flex-start; flex-wrap: wrap;">'
        + left_card
        + right_card
        + "</div>"
        + _build_legend_html(show_violations=highlight_violations)
        + "</div>"
    )


# ---------------------------------------------------------------------------
# 3. render_step_history (tương thích ngược Demo 6×6 trên main)
# ---------------------------------------------------------------------------

def render_step_history(
    quiz_1d: np.ndarray,
    step_history: list,
    n_size: int = 9,
    delay: float = 0.25,
    title: Optional[str] = None,
) -> None:
    """Phát lại trực quan từng bước mở ô của 1 thuật toán (Colab / Jupyter / terminal).

    Giữ nguyên chữ ký và hành vi của phiên bản trước (Demo 6×6 trên nhánh ``main``).
    """
    use_nb = _is_ipython_notebook()
    if use_nb:
        from IPython.display import HTML, clear_output, display  # type: ignore

    total_masks = int(np.sum(np.asarray(quiz_1d) == 0))
    step_history = step_history or []
    total_steps = len(step_history)

    if total_steps == 0:
        if use_nb:
            display(HTML(render_board_html(quiz_1d, None, n_size=n_size, title=title)))
        else:
            _render_terminal(quiz_1d, _make_empty_step_item(quiz_1d), n_size, title=title)
        return

    for step_item in step_history:
        if use_nb:
            clear_output(wait=True)
            display(HTML(render_board_html(quiz_1d, step_item, n_size=n_size, title=title)))
        else:
            _render_terminal(quiz_1d, step_item, n_size, title=title)
        if delay > 0:
            time.sleep(delay)

    if use_nb:
        print(f"\n🎉 Hoàn tất! Đã mở {total_masks} ô trong {total_steps} bước.")
    else:
        print(f"\nHoan tat! Da mo {total_masks} o trong {total_steps} buoc.")


# ---------------------------------------------------------------------------
# 4. render_side_by_side_history
# ---------------------------------------------------------------------------

def _frame_side(history: list, step_idx: int) -> Tuple[Optional[dict], bool]:
    """Lấy step_item của 1 bên tại khung hình ``step_idx`` và cờ hoàn tất.

    Khi bên đó đã hết bước: giữ bước cuối và trả ``finished=True``.
    History rỗng: trả ``(None, False)`` (hiển thị bảng đề + nhãn "Chưa có lịch sử").
    """
    if not history:
        return None, False
    if step_idx < len(history):
        return history[step_idx], False
    return history[-1], True


def render_side_by_side_history(
    quiz_1d: np.ndarray,
    left_history: list,
    right_history: list,
    n_size: int = 9,
    delay: float = 0.25,
    left_title: str = DEFAULT_LEFT_TITLE,
    right_title: str = DEFAULT_RIGHT_TITLE,
    highlight_violations: bool = False,
) -> None:
    """Phát lại song song quá trình mở ô của 2 thuật toán.

    ``highlight_violations=True`` → tô đỏ nhạt các ô điền vi phạm luật Sudoku (chỉ HTML).

    Duyệt ``max(len(left_history), len(right_history))`` bước. Bên nào kết thúc sớm
    giữ nguyên bảng cuối với nhãn ``✅ Đã hoàn tất`` (không highlight lại ô cũ).
    Sau bước cuối hiển thị thêm 1 khung tổng kết với cả hai bên ở trạng thái hoàn tất.

    Trong Jupyter/Colab dùng ``clear_output(wait=True)`` + ``display(HTML(...))``;
    trên terminal in 1 dòng tóm tắt mỗi bước và 2 bảng ASCII ở khung cuối.
    """
    use_nb = _is_ipython_notebook()
    if use_nb:
        from IPython.display import HTML, clear_output, display  # type: ignore

    left_history = left_history or []
    right_history = right_history or []
    len_l, len_r = len(left_history), len(right_history)
    total_steps = max(len_l, len_r)

    def _show(step_idx: int, final: bool) -> None:
        l_item, l_done = _frame_side(left_history, step_idx)
        r_item, r_done = _frame_side(right_history, step_idx)
        if final:
            l_done, r_done = l_item is not None, r_item is not None
        if use_nb:
            clear_output(wait=True)
            display(HTML(render_side_by_side_html(
                quiz_1d, l_item, r_item, n_size=n_size,
                left_title=left_title, right_title=right_title,
                left_finished=l_done, right_finished=r_done,
                highlight_violations=highlight_violations,
            )))
        elif final:
            _render_side_by_side_terminal(
                quiz_1d, l_item, r_item, n_size,
                left_title, right_title, left_done=l_done, right_done=r_done,
            )
        else:
            _safe_print(
                f"[{step_idx + 1:>3}/{total_steps}] "
                f"L: {_summary_text(quiz_1d, l_item, n_size, l_done)} || "
                f"R: {_summary_text(quiz_1d, r_item, n_size, r_done)}"
            )

    for step_idx in range(total_steps):
        _show(step_idx, final=False)
        if delay > 0:
            time.sleep(delay)
    _show(max(total_steps - 1, 0), final=True)

    if use_nb:
        print(f"\n🎉 Hoàn tất đối sánh! Trái: {len_l} bước | Phải: {len_r} bước.")
    else:
        print(f"\nHoan tat doi sanh! Trai: {len_l} buoc | Phai: {len_r} buoc.")


# ---------------------------------------------------------------------------
# 5. Terminal fallbacks (ngoài Jupyter / Colab)
# ---------------------------------------------------------------------------

def _summary_text(quiz_1d: np.ndarray, step_item: Optional[dict], n_size: int, is_done: bool) -> str:
    """Tóm tắt 1 dòng ASCII cho 1 bên ở 1 bước."""
    if step_item is None:
        return "(khong co lich su)"
    info = _parse_step_item(np.asarray(quiz_1d, dtype=np.int64).reshape(-1), step_item, n_size)
    if is_done:
        return f"#{info['step']} DA HOAN TAT, dien {info['opened']}/{info['total_masks']}"
    coords = ",".join(f"({i // n_size},{i % n_size})" for i in info["indices"][:2]) or "-"
    if len(info["indices"]) > 2:
        coords += f"+{len(info['indices']) - 2}"
    m = "-" if info["avg_margin"] is None else f"{info['avg_margin']:.2f}"
    return f"#{info['step']} mo {len(info['indices'])} {coords} m={m}, dien {info['opened']}/{info['total_masks']}"


def _format_board_ascii_lines(
    quiz_1d: np.ndarray,
    step_item: Optional[dict],
    n_size: int,
    title: Optional[str] = None,
    is_done: bool = False,
) -> List[str]:
    """Sinh các dòng ASCII biểu diễn 1 bảng Sudoku cho terminal."""
    quiz_arr = np.asarray(quiz_1d, dtype=np.int64).reshape(-1)
    info = _parse_step_item(quiz_arr, step_item, n_size)
    board = info["board"]
    box_r, box_c = _get_box_dims(n_size)
    highlight = set() if is_done else info["index_set"]

    lines: List[str] = []
    if title:
        lines.append(f"{title}{' [DA HOAN TAT]' if is_done else ''}")
    m = "-" if (is_done or info["avg_margin"] is None) else f"{info['avg_margin']:.3f}"
    lines.append(
        f"Buoc #{info['step']} | Mo: {0 if is_done else len(info['indices'])} | "
        f"Margin: {m} | Dien: {info['opened']}/{info['total_masks']}"
    )

    h_line = "+" + "+".join(["-" * (box_c * 3)] * max(1, n_size // box_c)) + "+"
    for r in range(n_size):
        if r % box_r == 0:
            lines.append(h_line)
        row = "|"
        for c in range(n_size):
            idx = r * n_size + c
            val = int(board[idx])
            if c > 0 and c % box_c == 0:
                row += "|"
            if idx in highlight and quiz_arr[idx] == 0:
                row += f"[{val}]"
            elif val != 0:
                row += f" {val} "
            else:
                row += " . "
        lines.append(row + "|")
    lines.append(h_line)
    return lines


def _render_terminal(
    quiz_1d: np.ndarray,
    step_item: dict,
    n_size: int,
    title: Optional[str] = None,
) -> None:
    """In 1 bảng Sudoku ra terminal (fallback khi không có IPython)."""
    import os

    if sys.stdout and hasattr(sys.stdout, "isatty") and sys.stdout.isatty():
        os.system("cls" if os.name == "nt" else "clear")
    is_done = int(np.sum(np.asarray(step_item["board_state"]) == 0)) == 0
    for line in _format_board_ascii_lines(quiz_1d, step_item, n_size, title=title, is_done=is_done):
        _safe_print(line)


def _render_side_by_side_terminal(
    quiz_1d: np.ndarray,
    left_item: Optional[dict],
    right_item: Optional[dict],
    n_size: int,
    left_title: str,
    right_title: str,
    left_done: bool = False,
    right_done: bool = False,
) -> None:
    """In 2 bảng Sudoku ASCII song song ra terminal."""
    left_lines = _format_board_ascii_lines(quiz_1d, left_item, n_size, title=left_title, is_done=left_done)
    right_lines = _format_board_ascii_lines(quiz_1d, right_item, n_size, title=right_title, is_done=right_done)
    col_width = max(len(s) for s in left_lines) + 4
    for i in range(max(len(left_lines), len(right_lines))):
        l_str = left_lines[i] if i < len(left_lines) else ""
        r_str = right_lines[i] if i < len(right_lines) else ""
        _safe_print(f"{l_str:<{col_width}}{r_str}")


# ---------------------------------------------------------------------------
# Self-test nhanh: python -m src.visualizer
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        from src.interfaces import generate_mock_data, generate_mock_step_history
    except ImportError:
        from interfaces import generate_mock_data, generate_mock_step_history  # type: ignore

    for ns in (4, 6, 9):
        q, _ = generate_mock_data(num_samples=1, n_size=ns)
        h = generate_mock_step_history(q[0], n_size=ns)
        out = render_board_html(q[0], h[0] if h else None, n_size=ns, title=f"{ns}x{ns}")
        assert out.count('<td class="sdk-cell') == ns * ns and "nan" not in out.lower()
        _safe_print(f"[PASS] render_board_html {ns}x{ns}: {ns * ns} ô")

    q9, _ = generate_mock_data(num_samples=1, n_size=9)
    hl = generate_mock_step_history(q9[0], n_size=9)
    hr = generate_mock_step_history(q9[0], n_size=9)
    render_side_by_side_history(q9[0], hl[:3], hr[:6], n_size=9, delay=0.0)
    _safe_print("[PASS] render_side_by_side_history lệch độ dài")
