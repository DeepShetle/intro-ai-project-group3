"""
src/visualizer.py – TV5: Trực quan hóa quá trình giải Sudoku (4×4, 6×6, 9×9)
=============================================================================
Cung cấp:
  - render_board_html          : Xuất 1 bảng Sudoku dạng HTML/CSS có tô màu & metadata.
  - render_side_by_side_html   : Đặt 2 bảng Sudoku cạnh nhau (Flexbox) kèm Legend chung.
  - render_step_history        : Phát lại từng bước mở ô đơn lẻ (tương thích ngược 6×6 & 9×9).
  - render_side_by_side_history: Phát lại song song 2 lịch sử giải đố (ví dụ MRV vs MDM Margin).
"""

from __future__ import annotations

import html as _html
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Kích thước khối con (subgrid box) theo n_size
# ---------------------------------------------------------------------------
BOX_DIMS: Dict[int, Tuple[int, int]] = {
    4: (2, 2),  # 4×4 : khối 2×2
    6: (2, 3),  # 6×6 : khối 2×3
    9: (3, 3),  # 9×9 : khối 3×3
}


def _get_box_dims(n_size: int) -> Tuple[int, int]:
    """Trả về kích thước (box_r, box_c) của khối con theo n_size."""
    if n_size in BOX_DIMS:
        return BOX_DIMS[n_size]
    root = max(1, int(round(n_size ** 0.5)))
    return root, root


def _is_ipython_notebook() -> bool:
    """Kiểm tra có đang chạy trong môi trường Jupyter / Google Colab hay không."""
    try:
        from IPython import get_ipython  # type: ignore

        ip = get_ipython()
        if ip is None:
            return False
        # ZMQInteractiveShell (Jupyter/VSCode) hoặc Shell (Google Colab)
        shell_name = ip.__class__.__name__
        return shell_name in ("ZMQInteractiveShell", "Shell") or hasattr(ip, "kernel")
    except Exception:
        return False


def _format_coords(unmasked_indices: List[int], n_size: int, max_items: int = 3) -> str:
    """Định dạng danh sách chỉ số 1D thành chuỗi tọa độ (r, c)."""
    if not unmasked_indices:
        return "&mdash;"
    coords = [f"({int(idx) // n_size}, {int(idx) % n_size})" for idx in unmasked_indices]
    if len(coords) <= max_items:
        return ", ".join(coords)
    extra = len(coords) - max_items
    return f"{', '.join(coords[:max_items])} (+{extra})"


def _build_shared_css() -> str:
    """Sinh khối CSS dùng chung cho bảng đơn và chế độ chiếu song song."""
    return """<style>
.sdk-sbs-wrap {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    max-width: 100%;
    margin: 8px auto;
}
.sdk-sbs-row {
    display: flex;
    gap: 24px;
    justify-content: center;
    flex-wrap: wrap;
    align-items: flex-start;
}
.sdk-container {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    display: inline-flex;
    flex-direction: column;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 10px 12px;
    margin: 4px;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
    box-sizing: border-box;
    max-width: 100%;
}
.sdk-title-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 6px;
    padding-bottom: 5px;
    border-bottom: 1px solid #e2e8f0;
}
.sdk-title-text {
    font-size: 13.5px;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.3;
}
.sdk-done-badge {
    display: inline-block;
    background: #dcfce7;
    color: #15803d;
    border: 1px solid #86efac;
    border-radius: 999px;
    padding: 1px 8px;
    font-size: 11px;
    font-weight: 700;
    white-space: nowrap;
}
.sdk-status {
    background: #1e293b;
    color: #f8fafc;
    padding: 7px 10px;
    border-radius: 6px;
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
}
.sdk-stat-item {
    display: flex;
    flex-direction: column;
    line-height: 1.25;
}
.sdk-status .lbl {
    color: #94a3b8;
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.3px;
}
.sdk-status .val {
    font-weight: 700;
    font-size: 13px;
    color: #f8fafc;
}
.sdk-grid-holder {
    display: flex;
    justify-content: center;
    overflow-x: auto;
}
.sdk-grid {
    border-collapse: collapse;
    border: 2.5px solid #1e293b;
    background: #ffffff;
    margin: 0 auto;
}
.sdk-cell {
    text-align: center;
    vertical-align: middle;
    border: 1px solid #cbd5e1;
    box-sizing: border-box;
    user-select: none;
    line-height: 1;
}
.sdk-cell-4 { width: 44px; height: 44px; font-size: 19px; }
.sdk-cell-6 { width: 40px; height: 40px; font-size: 17px; }
.sdk-cell-9 { width: 33px; height: 33px; font-size: 14.5px; }
.c-given {
    background-color: #eff6ff;
    color: #1e3a8a;
    font-weight: 700;
}
.c-new-hi {
    background-color: #bbf7d0;
    color: #14532d;
    font-weight: 800;
    box-shadow: inset 0 0 0 2px #16a34a;
}
.c-new-lo {
    background-color: #fed7aa;
    color: #9a3412;
    font-weight: 800;
    box-shadow: inset 0 0 0 2px #ea580c;
}
.c-prev {
    background-color: #ffffff;
    color: #0f172a;
    font-weight: 600;
}
.c-mask {
    background-color: #ffffff;
    color: #cbd5e1;
    font-weight: 400;
}
.sdk-footer {
    margin-top: 8px;
}
.sdk-prog-track {
    background: #e2e8f0;
    border-radius: 999px;
    height: 6px;
    overflow: hidden;
}
.sdk-prog-fill {
    background: linear-gradient(90deg, #2563eb, #16a34a);
    height: 6px;
    border-radius: 999px;
}
.sdk-prog-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11.5px;
    color: #475569;
    margin-top: 4px;
    gap: 8px;
}
.sdk-legend {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    align-items: center;
    gap: 12px 18px;
    margin-top: 12px;
    padding: 8px 14px;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    font-size: 12px;
    color: #334155;
}
.sdk-legend-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
}
.sdk-swatch {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 18px;
    height: 18px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 700;
    box-sizing: border-box;
}
</style>"""


def _make_empty_step_item(quiz_1d: np.ndarray) -> Dict:
    """Tạo một step_item mặc định an toàn khi history rỗng hoặc None."""
    return {
        "step": 0,
        "unmasked_indices": [],
        "values": [],
        "margins": [],
        "board_state": np.asarray(quiz_1d, dtype=np.int64).copy(),
    }


def _render_board_card_html(
    quiz_1d: np.ndarray,
    step_item: Optional[dict],
    n_size: int = 9,
    title: Optional[str] = None,
    is_completed: Optional[bool] = None,
) -> str:
    """Render phần thẻ HTML của 1 bảng Sudoku (không lặp thẻ <style>)."""
    quiz_arr = np.asarray(quiz_1d, dtype=np.int64)
    item = step_item if step_item is not None else _make_empty_step_item(quiz_arr)

    box_r, box_c = _get_box_dims(n_size)
    board = np.asarray(item["board_state"], dtype=np.int64)
    unmasked_indices = [int(idx) for idx in item.get("unmasked_indices", [])]
    unmasked_set = set(unmasked_indices)
    margins = [float(m) for m in item.get("margins", [])]
    step_num = int(item.get("step", 0))

    margin_map = {idx: m for idx, m in zip(unmasked_indices, margins)}

    # Tính toán các chỉ số metadata
    num_unmasked = len(unmasked_indices)
    coords_str = _format_coords(unmasked_indices, n_size)

    if len(margins) > 0:
        avg_margin = float(np.mean(margins))
        margin_color = "#4ade80" if avg_margin >= 0.5 else "#fb923c"
        margin_text = f"{avg_margin:.3f}"
    else:
        margin_color = "#94a3b8"
        margin_text = "&mdash;"

    total_masks = int(np.sum(quiz_arr == 0))
    opened_masks = int(np.sum((quiz_arr == 0) & (board != 0)))
    num_remaining = int(np.sum(board == 0))
    pct = (opened_masks / total_masks * 100.0) if total_masks > 0 else 100.0

    completed = bool(is_completed) if is_completed is not None else False

    if n_size <= 4:
        size_cls = "sdk-cell-4"
    elif n_size <= 6:
        size_cls = "sdk-cell-6"
    else:
        size_cls = "sdk-cell-9"

    # Thanh tiêu đề + nhãn hoàn tất (nếu có)
    header_html = ""
    if title is not None or completed:
        safe_title = _html.escape(title) if title else f"Sudoku {n_size}&times;{n_size}"
        badge_html = (
            '<span class="sdk-done-badge">&#9989; Đã hoàn tất</span>'
            if completed
            else ""
        )
        header_html = (
            '<div class="sdk-title-bar">'
            f'<span class="sdk-title-text">{safe_title}</span>'
            f"{badge_html}"
            "</div>"
        )

    # Thanh metadata phía trên bảng
    status_html = (
        '<div class="sdk-status">'
        f'<div class="sdk-stat-item"><span class="lbl">Bước</span>'
        f'<span class="val">#{step_num}</span></div>'
        f'<div class="sdk-stat-item"><span class="lbl">Số ô vừa mở</span>'
        f'<span class="val">{num_unmasked}</span></div>'
        f'<div class="sdk-stat-item"><span class="lbl">Tọa độ (r, c)</span>'
        f'<span class="val">{coords_str}</span></div>'
        f'<div class="sdk-stat-item"><span class="lbl">Margin TB</span>'
        f'<span class="val" style="color:{margin_color}">{margin_text}</span></div>'
        "</div>"
    )

    # Lưới ô Sudoku n_size × n_size
    rows: List[str] = []
    for r in range(n_size):
        cells: List[str] = []
        for c in range(n_size):
            idx = r * n_size + c
            val = int(board[idx])

            if quiz_arr[idx] != 0:
                cls = "c-given"
                txt = str(int(quiz_arr[idx]))
            elif idx in unmasked_set:
                cls = "c-new-hi" if margin_map.get(idx, 0.0) >= 0.5 else "c-new-lo"
                txt = str(val) if val != 0 else "?"
            elif val != 0:
                cls = "c-prev"
                txt = str(val)
            else:
                cls = "c-mask"
                txt = "&middot;"

            # Đường viền phân khối đậm 2.5px solid #1e293b
            bdr: List[str] = []
            if r > 0 and r % box_r == 0:
                bdr.append("border-top:2.5px solid #1e293b")
            if c > 0 and c % box_c == 0:
                bdr.append("border-left:2.5px solid #1e293b")

            style_attr = f' style="{";".join(bdr)}"' if bdr else ""
            cells.append(
                f'<td class="sdk-cell {size_cls} {cls}"{style_attr}>{txt}</td>'
            )
        rows.append("<tr>" + "".join(cells) + "</tr>")

    grid_html = (
        '<div class="sdk-grid-holder">'
        '<table class="sdk-grid"><tbody>'
        + "".join(rows)
        + "</tbody></table></div>"
    )

    # Thanh tiến độ phía dưới bảng
    done_inline = (
        '<span>&#9989; Đã hoàn tất</span>'
        if completed and title is None
        else f"<span>Còn trống: {num_remaining}</span>"
    )
    footer_html = (
        '<div class="sdk-footer">'
        '<div class="sdk-prog-track">'
        f'<div class="sdk-prog-fill" style="width:{pct:.1f}%"></div>'
        "</div>"
        '<div class="sdk-prog-meta">'
        f"<span>Tiến độ đã điền: <strong>{opened_masks}/{total_masks}</strong> ô trống ({pct:.0f}%)</span>"
        f"{done_inline}"
        "</div>"
        "</div>"
    )

    return (
        '<div class="sdk-container">'
        + header_html
        + status_html
        + grid_html
        + footer_html
        + "</div>"
    )


# ---------------------------------------------------------------------------
# 1. render_board_html
# ---------------------------------------------------------------------------

def render_board_html(
    quiz_1d: np.ndarray,
    step_item: dict,
    n_size: int = 9,
    title: Optional[str] = None,
) -> str:
    """Xuất bảng Sudoku dạng lưới HTML/CSS có kẻ khung khối con và tô màu.

    Hỗ trợ tự động chia khối con theo ``n_size``:
      - ``9×9``: khối ``3×3``
      - ``6×6``: khối ``2×3``
      - ``4×4``: khối ``2×2``

    Quy tắc tô màu
    --------------
    * **Đề bài** (``quiz_1d[idx] != 0``): chữ xanh đậm ``#1e3a8a``, nền ``#eff6ff``.
    * **Mở mới tự tin cao** (``margin >= 0.5``): nền xanh lá ``#bbf7d0``, chữ ``#14532d``.
    * **Mở mới tự tin thấp** (``margin < 0.5``): nền cam ``#fed7aa``, chữ ``#9a3412``.
    * **Đã mở từ bước trước**: nền trắng ``#ffffff``, chữ đen ``#0f172a``.
    * **Đang [MASK]** (``0``): nền trắng, dấu chấm mờ.

    Parameters
    ----------
    quiz_1d : np.ndarray, shape (L,), dtype int64
        Bảng đề gốc (0 = [MASK]).
    step_item : dict
        Một phần tử trong ``step_history`` với 5 khóa chuẩn Data Contract.
    n_size : int
        Kích thước bảng (4, 6, hoặc 9; mặc định 9).
    title : str | None
        Tiêu đề hiển thị phía trên bảng (tùy chọn).

    Returns
    -------
    html : str
        Chuỗi HTML hiển thị bảng Sudoku kèm thanh metadata.
    """
    is_done = bool(step_item.get("_frozen_done", False)) if isinstance(step_item, dict) else False
    card = _render_board_card_html(
        quiz_1d=quiz_1d,
        step_item=step_item,
        n_size=n_size,
        title=title,
        is_completed=is_done,
    )
    return _build_shared_css() + card


# ---------------------------------------------------------------------------
# 2. render_side_by_side_html
# ---------------------------------------------------------------------------

def _prepare_side_item(
    quiz_1d: np.ndarray,
    item: Optional[dict],
    other_item: Optional[dict],
) -> Tuple[dict, bool]:
    """Chuẩn hóa step_item cho 1 phía khi đặt 2 bảng cạnh nhau.

    Xử lý an toàn khi một thuật toán có ít bước hơn thuật toán còn lại:
    giữ nguyên trạng thái cuối cùng, tắt highlight bước cũ và gắn cờ hoàn tất.
    """
    if item is None:
        empty_item = _make_empty_step_item(quiz_1d)
        return empty_item, True

    explicit_frozen = bool(item.get("_frozen_done", False))
    board = np.asarray(item["board_state"], dtype=np.int64)
    rem = int(np.sum(board == 0))

    my_step = int(item.get("step", 0))
    other_step = int(other_item.get("step", 0)) if other_item is not None else my_step

    # Phát hiện trường hợp bên này đã dừng ở bước nhỏ hơn trong khi bên kia tiếp tục tăng bước
    lagging_behind = (
        other_item is not None
        and ((min(my_step, other_step) >= 1 and my_step < other_step) or (my_step + 1 < other_step))
    )

    if explicit_frozen or lagging_behind:
        frozen_item = {
            "step": my_step,
            "unmasked_indices": [],
            "values": [],
            "margins": [],
            "board_state": board,
        }
        return frozen_item, True

    # Nếu tại bước hiện tại bên này vừa điền hết toàn bộ ô trống
    is_completed = rem == 0
    return item, is_completed


def _build_legend_html() -> str:
    """Tạo thanh chú giải màu chung (Legend) đặt phía dưới cùng."""
    return (
        '<div class="sdk-legend">'
        '<span class="sdk-legend-item">'
        '<span class="sdk-swatch" style="background:#eff6ff;color:#1e3a8a;border:1px solid #93c5fd;">9</span>'
        "<span>Đề bài (Xanh đậm)</span>"
        "</span>"
        '<span class="sdk-legend-item">'
        '<span class="sdk-swatch" style="background:#bbf7d0;color:#14532d;border:2px solid #16a34a;">5</span>'
        "<span>Mở mới Margin cao &ge; 0.5 / 1 ứng viên (Xanh lá)</span>"
        "</span>"
        '<span class="sdk-legend-item">'
        '<span class="sdk-swatch" style="background:#fed7aa;color:#9a3412;border:2px solid #ea580c;">3</span>'
        "<span>Mở mới Margin thấp &lt; 0.5 / &gt;1 ứng viên (Cam)</span>"
        "</span>"
        '<span class="sdk-legend-item">'
        '<span class="sdk-swatch" style="background:#ffffff;color:#0f172a;border:1px solid #cbd5e1;">7</span>'
        "<span>Đã mở bước trước</span>"
        "</span>"
        '<span class="sdk-legend-item">'
        '<span class="sdk-swatch" style="background:#ffffff;color:#cbd5e1;border:1px solid #cbd5e1;">&middot;</span>'
        "<span>Đang [MASK] (Trắng)</span>"
        "</span>"
        "</div>"
    )


def render_side_by_side_html(
    quiz_1d: np.ndarray,
    left_step_item: Optional[dict],
    right_step_item: Optional[dict],
    n_size: int = 9,
    left_title: str = "CSP — MRV + Forward Checking",
    right_title: str = "MDM — Top Probability Margin",
) -> str:
    """Đặt 2 bảng Sudoku cạnh nhau bằng CSS Flexbox để đối sánh trực tiếp thứ tự mở ô.

    Xử lý an toàn trường hợp 2 thuật toán có tổng số bước khác nhau: khi một bên
    đã giải xong trước, giữ nguyên trạng thái cuối cùng kèm nhãn ``✅ Đã hoàn tất``
    trong khi bên còn lại tiếp tục chạy.

    Parameters
    ----------
    quiz_1d : np.ndarray, shape (L,), dtype int64
        Bảng đề Sudoku gốc (0 = [MASK]).
    left_step_item : dict | None
        Phần tử ``step_history`` hiện tại của thuật toán bên trái (ví dụ CSP MRV).
    right_step_item : dict | None
        Phần tử ``step_history`` hiện tại của thuật toán bên phải (ví dụ MDM Margin).
    n_size : int
        Kích thước bảng (4, 6, hoặc 9; mặc định 9).
    left_title : str
        Tiêu đề bảng bên trái.
    right_title : str
        Tiêu đề bảng bên phải.

    Returns
    -------
    html : str
        Chuỗi HTML chứa 2 bảng song song và thanh Legend chung phía dưới.
    """
    norm_left, left_done = _prepare_side_item(quiz_1d, left_step_item, right_step_item)
    norm_right, right_done = _prepare_side_item(quiz_1d, right_step_item, left_step_item)

    left_card = _render_board_card_html(
        quiz_1d=quiz_1d,
        step_item=norm_left,
        n_size=n_size,
        title=left_title,
        is_completed=left_done,
    )
    right_card = _render_board_card_html(
        quiz_1d=quiz_1d,
        step_item=norm_right,
        n_size=n_size,
        title=right_title,
        is_completed=right_done,
    )

    return (
        _build_shared_css()
        + '<div class="sdk-sbs-wrap">'
        + '<div class="sdk-sbs-row" style="display: flex; gap: 24px; justify-content: center; flex-wrap: wrap;">'
        + left_card
        + right_card
        + "</div>"
        + _build_legend_html()
        + "</div>"
    )


# ---------------------------------------------------------------------------
# 3. render_step_history (Tương thích ngược cho Demo đơn lẻ 6×6 & 9×9)
# ---------------------------------------------------------------------------

def render_step_history(
    quiz_1d: np.ndarray,
    step_history: list,
    n_size: int = 9,
    delay: float = 0.25,
    title: Optional[str] = None,
) -> None:
    """Phát lại trực quan từng bước mở ô của 1 thuật toán trên Colab / Jupyter / terminal.

    Giữ nguyên chữ ký hàm tương thích ngược với Demo 6×6 trên nhánh ``main``.
    """
    use_nb = _is_ipython_notebook()
    if use_nb:
        from IPython.display import HTML, clear_output, display  # type: ignore

    total_masks = int(np.sum(np.asarray(quiz_1d) == 0))
    total_steps = len(step_history)

    if total_steps == 0:
        empty_item = _make_empty_step_item(quiz_1d)
        if use_nb:
            display(HTML(render_board_html(quiz_1d, empty_item, n_size=n_size, title=title)))
        else:
            _render_terminal(quiz_1d, empty_item, n_size, title=title)
        return

    for step_item in step_history:
        if use_nb:
            clear_output(wait=True)
            html_out = render_board_html(quiz_1d, step_item, n_size=n_size, title=title)
            display(HTML(html_out))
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

def render_side_by_side_history(
    quiz_1d: np.ndarray,
    left_history: list,
    right_history: list,
    n_size: int = 9,
    delay: float = 0.25,
    left_title: str = "CSP — MRV + Forward Checking",
    right_title: str = "MDM — Top Probability Margin",
) -> None:
    """Phát lại song song quá trình mở ô của 2 thuật toán qua từng bước thời gian.

    Chạy vòng lặp ``max(len(left_history), len(right_history))`` bước; nếu một bên
    hoàn tất sớm hơn thì giữ nguyên trạng thái cuối cùng kèm nhãn ``✅ Đã hoàn tất``.

    Parameters
    ----------
    quiz_1d : np.ndarray, shape (L,), dtype int64
        Bảng đề Sudoku gốc (0 = [MASK]).
    left_history : list
        Danh sách ``step_history`` của thuật toán bên trái.
    right_history : list
        Danh sách ``step_history`` của thuật toán bên phải.
    n_size : int
        Kích thước bảng (4, 6, hoặc 9; mặc định 9).
    delay : float
        Thời gian chờ giữa các bước (giây).
    left_title : str
        Tiêu đề bảng bên trái.
    right_title : str
        Tiêu đề bảng bên phải.
    """
    use_nb = _is_ipython_notebook()
    if use_nb:
        from IPython.display import HTML, clear_output, display  # type: ignore

    len_l = len(left_history)
    len_r = len(right_history)
    total_steps = max(len_l, len_r)

    if total_steps == 0:
        if use_nb:
            display(
                HTML(
                    render_side_by_side_html(
                        quiz_1d,
                        None,
                        None,
                        n_size=n_size,
                        left_title=left_title,
                        right_title=right_title,
                    )
                )
            )
        else:
            _render_side_by_side_terminal(
                quiz_1d,
                _make_empty_step_item(quiz_1d),
                _make_empty_step_item(quiz_1d),
                n_size=n_size,
                left_title=left_title,
                right_title=right_title,
                left_done=True,
                right_done=True,
            )
        return

    for step_idx in range(total_steps):
        if step_idx < len_l:
            left_item: Optional[dict] = left_history[step_idx]
        elif len_l > 0:
            left_item = {
                "step": int(left_history[-1]["step"]),
                "unmasked_indices": [],
                "values": [],
                "margins": [],
                "board_state": left_history[-1]["board_state"],
                "_frozen_done": True,
            }
        else:
            left_item = None

        if step_idx < len_r:
            right_item: Optional[dict] = right_history[step_idx]
        elif len_r > 0:
            right_item = {
                "step": int(right_history[-1]["step"]),
                "unmasked_indices": [],
                "values": [],
                "margins": [],
                "board_state": right_history[-1]["board_state"],
                "_frozen_done": True,
            }
        else:
            right_item = None

        if use_nb:
            clear_output(wait=True)
            html_out = render_side_by_side_html(
                quiz_1d=quiz_1d,
                left_step_item=left_item,
                right_step_item=right_item,
                n_size=n_size,
                left_title=left_title,
                right_title=right_title,
            )
            display(HTML(html_out))
        else:
            norm_l, done_l = _prepare_side_item(quiz_1d, left_item, right_item)
            norm_r, done_r = _prepare_side_item(quiz_1d, right_item, left_item)
            _render_side_by_side_terminal(
                quiz_1d=quiz_1d,
                left_item=norm_l,
                right_item=norm_r,
                n_size=n_size,
                left_title=left_title,
                right_title=right_title,
                left_done=done_l,
                right_done=done_r,
            )

        if delay > 0:
            time.sleep(delay)

    if use_nb:
        print(
            f"\n🎉 Hoàn tất đối sánh! Trái: {len_l} bước | Phải: {len_r} bước."
        )
    else:
        print(
            f"\nHoan tat doi sanh! Trai: {len_l} buoc | Phai: {len_r} buoc."
        )


# ---------------------------------------------------------------------------
# 5. Terminal Fallbacks (khi chạy ngoài môi trường Jupyter / Colab)
# ---------------------------------------------------------------------------

def _format_board_ascii_lines(
    quiz_1d: np.ndarray,
    step_item: dict,
    n_size: int,
    title: Optional[str] = None,
    is_done: bool = False,
) -> List[str]:
    """Sinh danh sách dòng ASCII biểu diễn 1 bảng Sudoku cho terminal."""
    box_r, box_c = _get_box_dims(n_size)
    quiz_arr = np.asarray(quiz_1d, dtype=np.int64)
    board = np.asarray(step_item["board_state"], dtype=np.int64)
    unmasked_indices = [int(i) for i in step_item.get("unmasked_indices", [])]
    unmasked_set = set(unmasked_indices)
    margins = [float(m) for m in step_item.get("margins", [])]
    step_num = int(step_item.get("step", 0))

    total_masks = int(np.sum(quiz_arr == 0))
    opened_masks = int(np.sum((quiz_arr == 0) & (board != 0)))
    avg_margin_str = f"{float(np.mean(margins)):.3f}" if margins else "-"
    coords_plain = (
        ", ".join(f"({i // n_size},{i % n_size})" for i in unmasked_indices[:2])
        if unmasked_indices
        else "-"
    )
    if len(unmasked_indices) > 2:
        coords_plain += f"(+{len(unmasked_indices) - 2})"

    lines: List[str] = []
    if title:
        done_tag = " [DA HOAN TAT]" if is_done else ""
        lines.append(f"{title}{done_tag}")

    lines.append(
        f"Buoc #{step_num} | Mo: {len(unmasked_indices)} {coords_plain} | "
        f"Margin: {avg_margin_str} | Dien: {opened_masks}/{total_masks}"
    )

    seg_width = box_c * 3
    num_segs = max(1, n_size // box_c)
    h_line = "+" + "+".join(["-" * seg_width] * num_segs) + "+"

    for r in range(n_size):
        if r % box_r == 0:
            lines.append(h_line)
        row_str = "|"
        for c in range(n_size):
            idx = r * n_size + c
            val = int(board[idx])
            if c > 0 and c % box_c == 0:
                row_str += "|"
            if quiz_arr[idx] != 0:
                row_str += f" {val} "
            elif idx in unmasked_set:
                row_str += f"[{val}]"
            elif val != 0:
                row_str += f" {val} "
            else:
                row_str += " . "
        row_str += "|"
        lines.append(row_str)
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
        print(line)


def _render_side_by_side_terminal(
    quiz_1d: np.ndarray,
    left_item: dict,
    right_item: dict,
    n_size: int,
    left_title: str,
    right_title: str,
    left_done: bool = False,
    right_done: bool = False,
) -> None:
    """In 2 bảng Sudoku song song ra terminal (fallback khi không có IPython)."""
    import os

    if sys.stdout and hasattr(sys.stdout, "isatty") and sys.stdout.isatty():
        os.system("cls" if os.name == "nt" else "clear")

    left_lines = _format_board_ascii_lines(
        quiz_1d, left_item, n_size, title=left_title, is_done=left_done
    )
    right_lines = _format_board_ascii_lines(
        quiz_1d, right_item, n_size, title=right_title, is_done=right_done
    )
    col_width = max((len(s) for s in left_lines), default=36) + 4
    max_rows = max(len(left_lines), len(right_lines))

    for i in range(max_rows):
        l_str = left_lines[i] if i < len(left_lines) else ""
        r_str = right_lines[i] if i < len(right_lines) else ""
        print(f"{l_str:<{col_width}}{r_str}")


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from html.parser import HTMLParser

    try:
        from src.interfaces import (
            generate_mock_data,
            generate_mock_step_history,
            validate_step_history,
        )
    except ImportError:
        from interfaces import (  # type: ignore
            generate_mock_data,
            generate_mock_step_history,
            validate_step_history,
        )

    class _StrictTagValidator(HTMLParser):
        """Bộ kiểm tra cân bằng thẻ HTML nghiêm ngặt."""

        VOID_TAGS = {"br", "hr", "img", "input", "meta", "link"}

        def __init__(self) -> None:
            super().__init__()
            self.stack: List[str] = []
            self.cell_count: int = 0
            self.table_count: int = 0

        def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
            attr_dict = dict(attrs)
            cls_str = attr_dict.get("class") or ""
            if tag == "td" and "sdk-cell" in cls_str.split():
                self.cell_count += 1
            if tag == "table" and "sdk-grid" in cls_str.split():
                self.table_count += 1
            if tag not in self.VOID_TAGS:
                self.stack.append(tag)

        def handle_endtag(self, tag: str) -> None:
            if tag in self.VOID_TAGS:
                return
            assert self.stack, f"Thẻ đóng dư thừa </{tag}> khi stack rỗng!"
            top = self.stack.pop()
            assert top == tag, f"Lệch thẻ HTML: mở <{top}> nhưng đóng </{tag}>!"

    def _validate_html(html_str: str) -> _StrictTagValidator:
        parser = _StrictTagValidator()
        parser.feed(html_str)
        parser.close()
        assert len(parser.stack) == 0, f"Còn thẻ HTML chưa đóng: {parser.stack}"
        return parser

    print("=" * 64)
    print("VISUALIZER.PY – SELF TEST (4x4, 6x6, 9x9 & SIDE-BY-SIDE)")
    print("=" * 64)

    for ns in (4, 6, 9):
        expected_cells = ns * ns
        print(f"\n[Test 1.{ns}] render_board_html cho bảng {ns}x{ns}")
        quizzes, _ = generate_mock_data(num_samples=1, n_size=ns)
        quiz = quizzes[0]
        history = generate_mock_step_history(quiz, n_size=ns)
        assert validate_step_history(history, seq_len=expected_cells)

        single_html = render_board_html(
            quiz, history[0], n_size=ns, title=f"Test Board {ns}x{ns}"
        )
        v_single = _validate_html(single_html)
        assert v_single.table_count == 1
        assert v_single.cell_count == expected_cells, (
            f"Số ô HTML ({v_single.cell_count}) != {expected_cells}"
        )
        assert "#1e293b" in single_html and "#cbd5e1" in single_html
        print(f"  [PASS] HTML hợp lệ, đủ {v_single.cell_count} ô cho {ns}x{ns}")

    print("\n[Test 2] render_side_by_side_html 9x9 & lệch tổng số bước")
    q9, _ = generate_mock_data(num_samples=1, n_size=9)
    quiz9 = q9[0]
    hist_mrv = generate_mock_step_history(quiz9, n_size=9)
    hist_mdm_full = generate_mock_step_history(quiz9, n_size=9)
    # Giả lập MDM gộp mở nhiều ô nên có ít bước hơn (cắt lấy nửa đầu + bước cuối hoàn tất)
    half = max(1, len(hist_mdm_full) // 2)
    hist_short = hist_mdm_full[:half]

    # Khi một bên đã kết thúc ở bước nhỏ hơn còn bên kia đang ở bước lớn hơn
    sbs_html_9 = render_side_by_side_html(
        quiz9,
        left_step_item=hist_short[-1],
        right_step_item=hist_mrv[-1],
        n_size=9,
    )
    v_sbs_9 = _validate_html(sbs_html_9)
    assert v_sbs_9.table_count == 2
    assert v_sbs_9.cell_count == 162, f"Kỳ vọng 162 ô (2x81), nhận {v_sbs_9.cell_count}"
    assert "Đã hoàn tất" in sbs_html_9
    assert "sdk-legend" in sbs_html_9
    print(f"  [PASS] Side-by-side 9x9 hợp lệ: {v_sbs_9.cell_count} ô (2x81), có Legend & nhãn hoàn tất")

    print("\n[Test 3] render_side_by_side_html tương thích ngược 6x6")
    q6, _ = generate_mock_data(num_samples=1, n_size=6)
    quiz6 = q6[0]
    h6_l = generate_mock_step_history(quiz6, n_size=6)
    h6_r = generate_mock_step_history(quiz6, n_size=6)
    sbs_html_6 = render_side_by_side_html(quiz6, h6_l[0], h6_r[0], n_size=6)
    v_sbs_6 = _validate_html(sbs_html_6)
    assert v_sbs_6.cell_count == 72, f"Kỳ vọng 72 ô (2x36), nhận {v_sbs_6.cell_count}"
    print(f"  [PASS] Side-by-side 6x6 hợp lệ: {v_sbs_6.cell_count} ô (2x36)")

    print("\n[Test 4] render_side_by_side_history với len(left) != len(right)")
    render_side_by_side_history(
        quiz9,
        left_history=hist_short[:2],
        right_history=hist_mrv[:4],
        n_size=9,
        delay=0.0,
    )
    print("  [PASS] render_side_by_side_history chạy mượt khi lệch số bước")

    print("\n" + "=" * 64)
    print("TẤT CẢ TESTS TRONG VISUALIZER.PY ĐÃ PASS! ✅")
    print("=" * 64)
