"""Nonogram (Picross) solver — make.fun "Nonogram Blitz" entry.

Reads one puzzle from /input/<id>.in, writes the solved grid to
/output/<id>.out.  Pure stdlib, no network.

Method: bitmask line solver (forward/backward DP over run placements)
run to a fixed point with a worklist.  Every hidden puzzle is guaranteed
line-solvable, so no search is needed in the normal path; a small
backtracking fallback exists only as a safety net.
"""

import os

# SEG[L][s] = bitmask of cells [s .. s+L-1]
SEG = [[((1 << L) - 1) << s for s in range(27)] for L in range(27)]
# CHUNK[v] = 8 chars for the 8 cells of byte v (bit b -> cell b)
CHUNK = ["".join("#" if (v >> b) & 1 else "." for b in range(8))
         for v in range(256)]

_cache = {}


def solve_line(n, runs, F, E):
    """Forced cells of one line.

    runs: tuple of run lengths.  F: known-filled mask, E: known-empty mask.
    Returns (forced_filled, forced_empty), or None if no placement fits.
    Bit i of a mask is cell i (0 = leftmost / topmost).
    """
    key = (n, runs, F, E)
    hit = _cache.get(key)
    if hit is not None:
        return hit

    k = len(runs)
    # ---- forward: pref[i] = bitmask of j (first j runs placed in
    # cells [0..i) with cell i-1 empty, or i == 0); endpos[i] = bitmask
    # of j (first j runs placed in [0..i) with cell i-1 filled as the
    # end of run j-1); doneF = bitmask of j+1 when run j ends exactly
    # at cell n-1.
    pref = [0] * (n + 1)
    pref[0] = 1
    endpos = [0] * (n + 1)
    doneF = 0
    for i in range(n):
        bits = pref[i]
        if bits:
            if not (F >> i) & 1:
                pref[i + 1] |= bits
            b = bits
            while b:
                lb = b & -b
                j = lb.bit_length() - 1
                b ^= lb
                if j >= k:
                    continue
                L = runs[j]
                e = i + L
                if e > n or (E & SEG[L][i]):
                    continue
                endpos[e] |= 1 << (j + 1)
                if e == n:
                    doneF |= 1 << (j + 1)
                elif not (F >> e) & 1:
                    pref[e + 1] |= 1 << (j + 1)
    if not ((pref[n] >> k) & 1) and not ((doneF >> k) & 1):
        _cache[key] = None
        return None

    # ---- backward: suff2[i] = bitmask of j (runs j.. placeable in
    # cells [i..n) with cell i empty, or i == n and j == k);
    # starts[s] = bitmask of j (run j starts at s with a valid suffix).
    suff2 = [0] * (n + 2)
    suff2[n] = 1 << k
    starts = [0] * (n + 1)
    for i in range(n, 0, -1):
        bits = suff2[i]
        if not bits:
            continue
        if not (F >> (i - 1)) & 1:
            suff2[i - 1] |= bits
        b = bits
        while b:
            lb = b & -b
            j = lb.bit_length() - 1
            b ^= lb
            if j == 0:
                continue
            L = runs[j - 1]
            s = i - L
            if s < 0 or (E & SEG[L][s]):
                continue
            if s == 0:
                starts[0] |= 1 << (j - 1)
            elif not (F >> (s - 1)) & 1:
                suff2[s - 1] |= 1 << (j - 1)
                starts[s] |= 1 << (j - 1)

    # ---- derive forced cells.  canF = cells filled in SOME placement
    # (union of all valid run placements); canE = cells empty in SOME
    # placement.  A cell is forced filled iff it cannot be empty, and
    # forced empty iff it cannot be filled.
    canF = 0
    for s in range(n):
        ok = starts[s] & pref[s]
        if not ok:
            continue
        b = ok
        while b:
            lb = b & -b
            j = lb.bit_length() - 1
            b ^= lb
            canF |= SEG[runs[j]][s]
    canE = 0
    for i in range(n):
        if (F >> i) & 1:
            continue
        if (pref[i] | endpos[i]) & (suff2[i + 1] | starts[i + 1]):
            canE |= 1 << i
    full = (1 << n) - 1
    forcedF = full & ~canE
    forcedE = full & ~canF

    res = (forcedF, forcedE)
    _cache[key] = res
    return res


def _propagate(n, row_clues, col_clues, rowF, rowE, colF, colE, stack):
    """Worklist propagation.  Mutates the four mask lists.
    Returns False on contradiction, True otherwise."""
    inq_r = bytearray(n)
    inq_c = bytearray(n)
    for t, i in stack:
        if t:
            inq_c[i] = 1
        else:
            inq_r[i] = 1
    full = (1 << n) - 1
    while stack:
        is_col, idx = stack.pop()
        if is_col:
            inq_c[idx] = 0
            r = solve_line(n, col_clues[idx], colF[idx], colE[idx])
            if r is None:
                return False
            fF, fE = r
            nf = fF & ~colF[idx] & full
            ne = fE & ~colE[idx] & full
            if nf:
                colF[idx] |= nf
                m = nf
                while m:
                    lb = m & -m
                    i = lb.bit_length() - 1
                    m ^= lb
                    rowF[i] |= 1 << idx
                    if not inq_r[i]:
                        inq_r[i] = 1
                        stack.append((0, i))
            if ne:
                colE[idx] |= ne
                m = ne
                while m:
                    lb = m & -m
                    i = lb.bit_length() - 1
                    m ^= lb
                    rowE[i] |= 1 << idx
                    if not inq_r[i]:
                        inq_r[i] = 1
                        stack.append((0, i))
        else:
            inq_r[idx] = 0
            r = solve_line(n, row_clues[idx], rowF[idx], rowE[idx])
            if r is None:
                return False
            fF, fE = r
            nf = fF & ~rowF[idx] & full
            ne = fE & ~rowE[idx] & full
            if nf:
                rowF[idx] |= nf
                m = nf
                while m:
                    lb = m & -m
                    j = lb.bit_length() - 1
                    m ^= lb
                    colF[j] |= 1 << idx
                    if not inq_c[j]:
                        inq_c[j] = 1
                        stack.append((1, j))
            if ne:
                rowE[idx] |= ne
                m = ne
                while m:
                    lb = m & -m
                    j = lb.bit_length() - 1
                    m ^= lb
                    colE[j] |= 1 << idx
                    if not inq_c[j]:
                        inq_c[j] = 1
                        stack.append((1, j))
    return True


def _search(n, row_clues, col_clues, rowF, rowE, colF, colE):
    """Backtracking fallback (hidden puzzles never need this)."""
    full = (1 << n) - 1
    for i in range(n):
        unknown = full & ~(rowF[i] | rowE[i])
        if unknown:
            lb = unknown & -unknown
            j = lb.bit_length() - 1
            for val in (1, 0):
                rF = rowF[:]
                rE = rowE[:]
                cF = colF[:]
                cE = colE[:]
                if val:
                    rF[i] |= 1 << j
                    cF[j] |= 1 << i
                else:
                    rE[i] |= 1 << j
                    cE[j] |= 1 << i
                if _propagate(n, row_clues, col_clues, rF, rE, cF, cE,
                              [(0, i), (1, j)]):
                    res = _search(n, row_clues, col_clues, rF, rE, cF, cE)
                    if res is not None:
                        return res
            return None
    return rowF


def solve(n, row_clues, col_clues):
    rowF = [0] * n
    rowE = [0] * n
    colF = [0] * n
    colE = [0] * n
    stack = [(0, i) for i in range(n)] + [(1, j) for j in range(n)]
    if _propagate(n, row_clues, col_clues, rowF, rowE, colF, colE, stack):
        full = (1 << n) - 1
        done = True
        for i in range(n):
            if (rowF[i] | rowE[i]) != full:
                done = False
                break
        if done:
            return rowF
        res = _search(n, row_clues, col_clues, rowF, rowE, colF, colE)
        if res is not None:
            return res
    return rowF


def main():
    names = os.listdir("/input")
    name = names[0]
    with open("/input/" + name, "rb") as f:
        lines = f.read().split(b"\n")
    n = int(lines[0])
    row_clues = []
    col_clues = []
    for t in range(n):
        s = lines[1 + t]
        row_clues.append(tuple(map(int, s.split())) if s else ())
    for t in range(n):
        s = lines[1 + n + t]
        col_clues.append(tuple(map(int, s.split())) if s else ())

    rows = solve(n, row_clues, col_clues)

    nb = (n + 7) // 8
    out = []
    for m in rows:
        out.append("".join(CHUNK[b] for b in m.to_bytes(nb, "little"))[:n])
    os.makedirs("/output", exist_ok=True)
    oname = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open("/output/" + oname, "w") as f:
        f.write("\n".join(out) + "\n")


main()
