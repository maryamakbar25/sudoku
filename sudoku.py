# app.py
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

# ---------- Core Sudoku Logic ---------- #

def create_initial_board():
    """
    Returns a 9x9 numpy array with 0 for empty cells.
    You can swap this puzzle with any other 9x9 grid.
    """
    puzzle = [
        [5, 3, 0, 0, 7, 0, 0, 0, 0],
        [6, 0, 0, 1, 9, 5, 0, 0, 0],
        [0, 9, 8, 0, 0, 0, 0, 6, 0],

        [8, 0, 0, 0, 6, 0, 0, 0, 3],
        [4, 0, 0, 8, 0, 3, 0, 0, 1],
        [7, 0, 0, 0, 2, 0, 0, 0, 6],

        [0, 6, 0, 0, 0, 0, 2, 8, 0],
        [0, 0, 0, 4, 1, 9, 0, 0, 5],
        [0, 0, 0, 0, 8, 0, 0, 7, 9],
    ]
    return np.array(puzzle, dtype=int)


def valid_numbers(board, r, c):
    """
    Given a board and a cell (r, c), return a sorted list of valid digits (1-9)
    that don't violate row, column, or 3x3 box constraints.
    """
    if board[r, c] != 0:
        return []

    used = set(board[r, :]) | set(board[:, c])

    br, bc = 3 * (r // 3), 3 * (c // 3)
    used |= set(board[br:br+3, bc:bc+3].flatten())

    used.discard(0)
    valid = [n for n in range(1, 10) if n not in used]
    return sorted(valid)


def probability_for_cell(board, r, c):
    """
    Equal probability over the set of valid digits.
    Returns dict {digit: probability}.
    """
    valid = valid_numbers(board, r, c)
    if not valid:
        return {}
    p = 1 / len(valid)
    return {d: p for d in valid}


def candidate_counts(board):
    """
    For each cell, compute number of valid candidates (0 if filled or no candidate).
    Returns 9x9 matrix.
    """
    counts = np.zeros_like(board)
    for r in range(9):
        for c in range(9):
            if board[r, c] == 0:
                counts[r, c] = len(valid_numbers(board, r, c))
            else:
                counts[r, c] = 0
    return counts


def best_next_move(board):
    """
    Find the empty cell with the fewest candidates (MRV heuristic).
    Returns (row, col, candidates_list) or None if no move.
    """
    best = None
    best_candidates = None

    for r in range(9):
        for c in range(9):
            if board[r, c] == 0:
                candidates = valid_numbers(board, r, c)
                if not candidates:
                    # Contradiction for this cell
                    continue
                if best is None or len(candidates) < len(best_candidates):
                    best = (r, c)
                    best_candidates = candidates

    if best is None:
        return None
    return best[0], best[1], best_candidates

# ---------- Streamlit App ---------- #

st.set_page_config(
    page_title="Sudoku Probability Explorer",
    layout="wide",
)

# Add Montserrat font
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@300;400;500;600;700;800;900&display=swap');
    
    /* Apply Montserrat font */
    * {
        font-family: 'Montserrat', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    }
    
    /* For headings */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Montserrat', sans-serif !important;
        font-weight: 700 !important;
    }
    
    /* For body text */
    body, .stMarkdown, .stText {
        font-family: 'Montserrat', sans-serif !important;
    }
    
    /* Make code elements same size as regular text */
    code, pre, .stCodeBlock {
        font-size: inherit !important;
        font-family: 'Montserrat', sans-serif !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("Sudoku (with some help)")

# Initialize session state
if "initial_board" not in st.session_state:
    st.session_state.initial_board = create_initial_board()
if "board" not in st.session_state:
    st.session_state.board = st.session_state.initial_board.copy()

board = st.session_state.board
initial_board = st.session_state.initial_board

# Sidebar controls
st.sidebar.header("Controls")
reset = st.sidebar.button("Reset Board to Initial Puzzle")
if reset:
    st.session_state.board = st.session_state.initial_board.copy()
    board = st.session_state.board

st.sidebar.markdown("---")
st.sidebar.write("Fill a cell manually (optional):")
row_input = st.sidebar.number_input("Row (1–9)", min_value=1, max_value=9, value=1, step=1)
col_input = st.sidebar.number_input("Col (1–9)", min_value=1, max_value=9, value=1, step=1)
val_input = st.sidebar.number_input("Value (1–9, 0=clear)", min_value=0, max_value=9, value=0, step=1)
apply_move = st.sidebar.button("Apply Value to Board")

if apply_move:
    r_idx, c_idx = row_input - 1, col_input - 1
    if initial_board[r_idx, c_idx] != 0:
        st.sidebar.error("Cannot change an original (given) cell.")
    else:
        st.session_state.board[r_idx, c_idx] = val_input
        board = st.session_state.board

# Intro text (full width)
st.write(
    """
Learn how to solve Sudoku using constraints and simple probability.

Use the sidebars to input a value between 1 and 9, or clear a cell by inputting 0.
When you get stuck, use the suggested next move to fill in the cell with the smallest number of candidates.

Scroll down to see the constraint heatmap and valid digits for a given cell.

"""
)

# Layout: board + suggested next move
col_board, col_move = st.columns([1.5, 0.375])

# ---------- Column 1: Sudoku Board ---------- #
with col_board:
    st.subheader("Current Sudoku Board")

    # Create a styled DataFrame for the board
    display_values = board.copy().astype(object)
    display_values[display_values == 0] = "·"

    df_board = pd.DataFrame(
        display_values,
        index=[f"R{r}" for r in range(1, 10)],
        columns=[f"C{c}" for c in range(1, 10)],
    )

    def style_board(val, r, c):
        # Highlight original vs user-entered vs empty
        if val == "·":
            return "color: black; background-color: #f5f5f5; font-size: 24px; padding: 20px; text-align: center;"
        else:
            if initial_board[r, c] != 0:
                # Original clue
                return "color: black; font-weight: bold; background-color: #e3f2fd; font-size: 24px; padding: 20px; text-align: center;"
            else:
                # User-filled value
                return "color: black; font-weight: bold; background-color: #e8f5e9; font-size: 24px; padding: 20px; text-align: center;"

    # Build style matrix
    style_matrix = df_board.copy()
    for r in range(9):
        for c in range(9):
            style_matrix.iat[r, c] = style_board(df_board.iat[r, c], r, c)

    styled_df = df_board.style.apply(lambda _: style_matrix.values, axis=None)
    
    # Add CSS to hide any overflow rows
    st.markdown("""
    <style>
    div[data-testid="stDataFrame"] > div {
        overflow: hidden !important;
        max-height: fit-content !important;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Calculate height: 9 rows * ~67px per row (with padding) = ~600px
    # Add some padding for header
    calculated_height = 9 * 67 + 50
    
    st.dataframe(
        styled_df,
        height=int(calculated_height),
    )

# ---------- Suggested Next Move Column ---------- #
with col_move:
    st.subheader("Suggested Next Move")
    move = best_next_move(board)
    if move is None:
        if np.all(board != 0):
            st.success("The puzzle is complete 🎉 Congratulations!")
        else:
            st.warning("No valid moves found.")
    else:
        r_best, c_best, cand_best = move
        cand_str = ", ".join(map(str, cand_best))
        st.markdown(
            f"""
**Suggested next move (Minimum Remaining Value):**

- Cell: **(R{r_best+1}, C{c_best+1})**
- Number of candidates: **{len(cand_best)}**
- Candidates: **{cand_str}**
"""
        )

        if st.button("Fill this cell", key="fill_move_side"):
            if initial_board[r_best, c_best] != 0:
                st.error("Cannot overwrite an original clue.")
            else:
                chosen_val = min(cand_best)
                st.session_state.board[r_best, c_best] = chosen_val
                st.rerun()

# Layout: heatmap + cell probability (side by side)
col_heatmap, col_cell = st.columns([1, 1])

# ---------- Heatmap Column ---------- #
with col_heatmap:
    st.subheader("Constraint Heatmap")

    counts = candidate_counts(board)
    counts_display = counts.copy().astype(float)
    counts_display[counts_display == 0] = np.nan  # hide filled cells in heatmap

    fig_heat = px.imshow(
        counts_display,
        text_auto=True,
        color_continuous_scale="Viridis",
        origin="upper",
        aspect="equal",
        labels=dict(color="# of Candidates"),
    )
    fig_heat.update_layout(
        title="Number of Valid Candidates per Cell (empty cells only)",
        xaxis_title="Column",
        yaxis_title="Row",
    )
    fig_heat.update_xaxes(
        tickmode="array",
        tickvals=list(range(9)),
        ticktext=[str(c) for c in range(1, 10)],
    )
    fig_heat.update_yaxes(
        tickmode="array",
        tickvals=list(range(9)),
        ticktext=[str(r) for r in range(1, 10)],
    )

    st.plotly_chart(fig_heat, use_container_width=True)

# ---------- Cell-Level Probability Column ---------- #
with col_cell:
    st.subheader("Cell Probability & Constraints")

    st.write("Choose a cell to analyze:")

    r_sel = st.number_input("Row (1–9)", min_value=1, max_value=9, value=1, step=1, key="row_sel")
    c_sel = st.number_input("Col (1–9)", min_value=1, max_value=9, value=1, step=1, key="col_sel")

    r_idx, c_idx = r_sel - 1, c_sel - 1

    if board[r_idx, c_idx] != 0:
        st.info(f"Cell (R{r_sel}, C{c_sel}) is already filled with **{int(board[r_idx, c_idx])}**.")
    else:
        valid = valid_numbers(board, r_idx, c_idx)
        probs = probability_for_cell(board, r_idx, c_idx)

        if not valid:
            st.error("No valid digits for this cell given the current board (contradiction).")
        else:
            valid_str = ", ".join(map(str, valid))
            st.markdown(f"**Valid digits for (R{r_sel}, C{c_sel}):** {valid_str}")

            prob_df = pd.DataFrame(
                {
                    "Digit": list(probs.keys()),
                    "Probability": list(probs.values()),
                }
            )

            st.table(prob_df.style.format({"Probability": "{:.3f}"}))

            # Bar chart of probabilities
            fig = px.bar(
                prob_df,
                x="Digit",
                y="Probability",
                title="Probability Distribution Over Valid Digits",
                range_y=[0, 1],
            )
            st.plotly_chart(fig, use_container_width=True)

