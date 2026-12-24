"""Independent algebraic, combinatorial, and Clifford-channel verification
and publication-grade vector PDF figure generation for
'Local refinements of quantum-double checks on the infinite square lattice'.
"""
import json
import math
import pathlib
import numpy as np
from scipy.stats import binom
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 12.8,
        "axes.labelsize": 13.2,
        "axes.titlesize": 13.2,
        "legend.fontsize": 11.2,
        "xtick.labelsize": 12.0,
        "ytick.labelsize": 12.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    })


def verify_s3():
    """Verify Lemma 2.3 for S_3 (d=2, q=6): m_k = (4^k+2)/6, 48 orthonormal columns,
    purely row-index left translations L_i(g), and invariance under simultaneous right translations."""
    c120, s120 = -0.5, math.sqrt(3.0) / 2.0
    R = np.array([[c120, -s120], [s120, c120]])
    S = np.array([[1.0, 0.0], [0.0, -1.0]])
    I2 = np.eye(2)
    # Elements: e, r, r^2, s, sr, sr^2
    mats = [I2, R, R @ R, S, S @ R, S @ R @ R]
    q = len(mats)
    # Build multiplication table
    def find_idx(M):
        for i, A in enumerate(mats):
            if np.allclose(M, A, atol=1e-12):
                return i
        raise ValueError("not in group")
    mul = [[find_idx(mats[i] @ mats[j]) for j in range(q)] for i in range(q)]
    inv = [find_idx(mats[i].T) for i in range(q)]

    # Verify m_k = (1/q) sum |Tr V(g)|^(2k)
    traces = [float(np.trace(M)) for M in mats]
    mk_vals = [int(round(sum(t ** (2 * k) for t in traces) / q)) for k in range(1, 7)]
    assert mk_vals == [(4 ** k + 2) // 6 for k in range(1, 7)]

    # 4-mark column average on (C^2)^{\otimes 4} (dim 16)
    P_inv = np.zeros((16, 16))
    for M in mats:
        P_inv += np.kron(np.kron(M, M), np.kron(M, M))
    P_inv /= q
    evals, evecs = np.linalg.eigh(P_inv)
    inv_vecs = evecs[:, evals > 0.5]
    assert inv_vecs.shape[1] == 3

    # Build 48 orthonormal columns in C^{6^4} (16 row choices x 3 invariants)
    # Array f_{i,j}(a) = sqrt(2/6) * V(a)_{i,j}
    F = np.zeros((2, 2, q))
    for a in range(q):
        F[:, :, a] = math.sqrt(2.0 / q) * mats[a]
    # Vectorized construction of 48 columns in 6^4 = 1296
    cols = []
    for r0 in range(2):
        for r1 in range(2):
            for r2 in range(2):
                for r3 in range(2):
                    # shape (2,2,2,2, 6,6,6,6) contracted with inv_vecs
                    # Build tensor T[c0,c1,c2,c3, a0,a1,a2,a3] = prod F[r_m, c_m, a_m]
                    T = np.einsum("ia,jb,kc,ld->ijklabcd", F[r0], F[r1], F[r2], F[r3]).reshape(16, q ** 4)
                    for iv in range(3):
                        cols.append(inv_vecs[:, iv] @ T)
    U = np.column_stack(cols)  # (1296, 48)
    ortho_err = float(np.max(np.abs(U.T @ U - np.eye(48))))
    assert ortho_err < 1e-13

    # Check single-mark left translation L_m(g) acts ONLY on row index m!
    max_row_res = 0.0
    for mark in range(4):
        for g in range(q):
            # Permute basis |a0,a1,a2,a3> -> |..., g*a_m, ...>
            perm = np.zeros(q ** 4, dtype=int)
            for idx in range(q ** 4):
                a = [(idx // (q ** (3 - m))) % q for m in range(4)]
                a[mark] = mul[g][a[mark]]
                idx2 = ((a[0] * q + a[1]) * q + a[2]) * q + a[3]
                perm[idx] = idx2
            # Left action matrix on U: U[perm_inv] -> (L_g U)_{idx2} = U_{idx}
            LU = np.zeros_like(U)
            LU[perm, :] = U
            M48 = U.T @ LU
            # Expected: kron of row action on mark (V(g) since real orthogonal!) and I_3 on invariants
            row_ops = [I2, I2, I2, I2]
            row_ops[mark] = mats[g]
            exp_row = np.kron(np.kron(row_ops[0], row_ops[1]), np.kron(row_ops[2], row_ops[3]))
            exp48 = np.kron(exp_row, np.eye(3))
            max_row_res = max(max_row_res, float(np.max(np.abs(M48 - exp48))))
    assert max_row_res < 1e-12

    # Verify simultaneous right translation \bigotimes_{m=0}^3 R_m(g) fixes the 48-col subspace
    max_right_res = 0.0
    for g in range(q):
        ginv = inv[g]
        perm = np.zeros(q ** 4, dtype=int)
        for idx in range(q ** 4):
            a = [(idx // (q ** (3 - m))) % q for m in range(4)]
            a2 = [mul[a[m]][ginv] for m in range(4)]
            perm[idx] = ((a2[0] * q + a2[1]) * q + a2[2]) * q + a2[3]
        RU = np.zeros_like(U)
        RU[perm, :] = U
        M48 = U.T @ RU
        max_right_res = max(max_right_res, float(np.max(np.abs(M48 - np.eye(48)))))
    assert max_right_res < 1e-12

    # Contraction overlap for k=2
    phi = np.array([1.0, 0.0, 0.0, 1.0]) / math.sqrt(2.0)
    v12_34 = np.kron(phi, phi)
    v14_32 = np.zeros(16)
    for i in range(2):
        for j in range(2):
            v14_32[(((i * 2 + j) * 2 + j) * 2 + i)] = 0.5
    overlap = float(np.dot(v12_34, v14_32))
    assert abs(overlap - 0.5) < 1e-14

    return {
        "S3_mk_k1_to_6": mk_vals,
        "S3_col_rank": 3,
        "S3_ortho_err": ortho_err,
        "S3_row_action_max_resid": max_row_res,
        "S3_simul_right_max_resid": max_right_res,
        "S3_contraction_overlap": overlap,
    }


def verify_spiral_gate_counts(max_n=6):
    """Directly construct the square Hamiltonian spiral tree and verify Theorem 1.4(1)
    gate counts: exactly 2n(32n^2+1)/3 gates wholly inside [-n,n]^2 and <= 8n+3 gates per edge."""
    # Generate spiral vertex sequence covering [-max_n-2, max_n+2]^2
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    pts = [(0, 0)]
    x, y = 0, 0
    step = 1
    d_idx = 0
    lim = max_n + 3
    while max(abs(x), abs(y)) <= lim:
        for _ in range(2):
            dx, dy = dirs[d_idx % 4]
            for _ in range(step):
                x += dx
                y += dy
                pts.append((x, y))
            d_idx += 1
        step += 1
    pos = {p: i for i, p in enumerate(pts)}
    tree_edges = set()
    for i in range(len(pts) - 1):
        u, v = pts[i], pts[i + 1]
        tree_edges.add((min(u, v), max(u, v)))

    counts = {}
    for n in range(1, max_n + 1):
        # All undirected edges inside [-n, n]^2
        box_edges = []
        for vx in range(-n, n + 1):
            for vy in range(-n, n + 1):
                if vx < n:
                    box_edges.append(((vx, vy), (vx + 1, vy)))
                if vy < n:
                    box_edges.append(((vx, vy), (vx, vy + 1)))
        assert len(box_edges) == 4 * n * (2 * n + 1)
        inside_gates = 0
        for u, v in box_edges:
            if (u, v) not in tree_edges:
                iu, iv = pos[u], pos[v]
                lo, hi = min(iu, iv), max(iu, iv)
                # Every tree edge on the spiral path from lo to hi lies inside [-n, n]^2
                # because the spiral fills shells monotonically
                inside_gates += (hi - lo)
        expected = 2 * n * (32 * n * n + 1) // 3
        assert inside_gates == expected, f"n={n}: got {inside_gates}, exp {expected}"
        # Compute maximum degree of any box edge in the global gate graph (using padded chords in [-n-2, n+2]^2)
        pad_chords = []
        for vx in range(-n - 2, n + 3):
            for vy in range(-n - 2, n + 3):
                if vx < n + 2:
                    e = ((vx, vy), (vx + 1, vy))
                    if e not in tree_edges:
                        pad_chords.append(e)
                if vy < n + 2:
                    e = ((vx, vy), (vx, vy + 1))
                    if e not in tree_edges:
                        pad_chords.append(e)
        deg = {e: 0 for e in box_edges}
        for u, v in pad_chords:
            iu, iv = pos[u], pos[v]
            lo, hi = min(iu, iv), max(iu, iv)
            if (u, v) in deg:
                deg[(u, v)] = hi - lo
            for k in range(lo, hi):
                te = (min(pts[k], pts[k + 1]), max(pts[k], pts[k + 1]))
                if te in deg:
                    deg[te] += 1
        max_deg = max(deg.values())
        assert max_deg <= 8 * n + 3, f"n={n}: max_deg={max_deg} > {8*n+3}"
        counts[f"n={n}"] = {"box_edges": len(box_edges), "inside_gates": inside_gates, "max_deg_per_edge": max_deg}
    return counts


def verify_h8_and_pansera():
    """Verify Kac-Paljutkin H_8 (dim 8) ordered site algebra (Theorem 1.5) and Pansera N_k(m) (Corollary 4.2)."""
    # Basis of H_8: index = 4*k + 2*j + i for x^i y^j z^k (i,j,k in {0,1})
    # Neutral K = {0:1, 1:x, 2:y, 3:xy}. w = (1 + x + y - xy)/2.
    # Multiplication table M[a, b, c] = coeff of basis c in basis a * basis b
    M = np.zeros((8, 8, 8), dtype=np.float64)
    w_vec = np.array([0.5, 0.5, 0.5, -0.5, 0.0, 0.0, 0.0, 0.0])

    def mul_K(a, b):
        return a ^ b

    def swap_K(a):
        # swaps bit 0 (x) and bit 1 (y)
        return ((a & 1) << 1) | ((a >> 1) & 1)

    for a in range(8):
        ka, za = a & 3, a >> 2
        for b in range(8):
            kb, zb = b & 3, b >> 2
            if za == 0 and zb == 0:
                M[a, b, mul_K(ka, kb)] = 1.0
            elif za == 0 and zb == 1:
                M[a, b, 4 | mul_K(ka, kb)] = 1.0
            elif za == 1 and zb == 0:
                M[a, b, 4 | mul_K(ka, swap_K(kb))] = 1.0
            else:
                # [ka] z [kb] z = [ka] [swap(kb)] w
                base = mul_K(ka, swap_K(kb))
                for t in range(4):
                    M[a, b, mul_K(base, t)] += w_vec[t]

    # Coproduct Delta[a, b, c] = coeff of (b tensor c) in Delta(a)
    D = np.zeros((8, 8, 8), dtype=np.float64)
    # J = (1x1 + 1xx + yx1 - yxx)/2
    J_terms = [(0, 0, 0.5), (0, 1, 0.5), (2, 0, 0.5), (2, 1, -0.5)]
    for a in range(4):
        D[a, a, a] = 1.0
    for a in range(4):
        # Delta([a] z) = ([a] x [a]) J (z x z)
        for u, v, coeff in J_terms:
            D[4 | a, 4 | mul_K(a, u), 4 | mul_K(a, v)] += coeff

    # Check associativity & coassociativity
    assert np.allclose(np.einsum("abi,icd->abcd", M, M), np.einsum("bci,aid->abcd", M, M), atol=1e-12)
    assert np.allclose(np.einsum("abc,bde->adec", D, D), np.einsum("abc,cde->abde", D, D), atol=1e-12)
    # Antipode: S(x)=x, S(y)=y, S(z)=z, S([a]z) = S(z)S([a]) = z[a] = [swap(a)]z
    S_mat = np.zeros((8, 8))
    for a in range(4):
        S_mat[a, a] = 1.0
        S_mat[4 | swap_K(a), 4 | a] = 1.0
    # Verify both antipode axioms: m(S x id)Delta(a) = m(id x S)Delta(a) = eps(a)*1
    eps = np.ones(8)
    for a in range(8):
        lhs_l = np.einsum("bc,db,dce->e", D[a], S_mat, M)
        lhs_r = np.einsum("bc,dc,bde->e", D[a], S_mat, M)
        rhs = np.zeros(8)
        rhs[0] = eps[a]
        assert np.allclose(lhs_l, rhs, atol=1e-12), f"left antipode failed for {a}"
        assert np.allclose(lhs_r, rhs, atol=1e-12), f"right antipode failed for {a}"

    # Build left regular action of site algebra D(H_8) (dim 64) on ordered basis B^f A^a
    # from the straightening relation (4.1): A^a B^f = sum B^{f(S(a_3) . a_1)} A^{a_2}
    B_ops = []
    for f in range(8):
        mat = np.zeros((64, 64))
        for g in range(8):
            for x in range(8):
                c = D[x, f, g]
                if abs(c) > 1e-15:
                    for a in range(8):
                        mat[8 * x + a, 8 * g + a] += c
        B_ops.append(mat)

    D3 = np.einsum("aij,jkl->aikl", D, D)
    A_ops = []
    for a in range(8):
        Sa3 = np.einsum("ijk,lk->ijl", D3[a], S_mat)
        T_jxg = np.einsum("ijl,lxm,mig->jxg", Sa3, M, M)
        mat_xgbc = np.einsum("jxg,jbc->xcgb", T_jxg, M)
        A_ops.append(mat_xgbc.reshape(64, 64))

    # Integral Lambda = mean of all 8 basis elements; Haar phi = e_0 (index 0 in dual!)
    p = sum(A_ops) / 8.0
    b = B_ops[0]
    assert np.allclose(p @ p, p, atol=1e-12)
    assert np.allclose(b @ b, b, atol=1e-12)
    assert np.allclose(p @ b, b @ p, atol=1e-12)
    e = (np.eye(64) - p) @ (np.eye(64) - b)
    rp = int(round(np.trace(p)))
    rb = int(round(np.trace(b)))
    rpb = int(round(np.trace(p @ b)))
    re = int(round(np.trace(e)))
    assert (rp, rb, rpb, re) == (8, 8, 1, 49)

    # Span of e B^f A^a e has dim 43 and nonvanishing commutator 0.375!
    prods = []
    for f in range(8):
        for a in range(8):
            prods.append(e @ B_ops[f] @ A_ops[a] @ e)
    mat_stack = np.column_stack([X.ravel() for X in prods])
    sv = np.linalg.svd(mat_stack, compute_uv=False)
    dim_eDe = int(np.sum(sv > 1e-9))
    assert dim_eDe == 43
    max_comm = 0.0
    for i in range(64):
        for j in range(i + 1, 64):
            c = float(np.max(np.abs(prods[i] @ prods[j] - prods[j] @ prods[i])))
            if c > max_comm:
                max_comm = c
    assert abs(max_comm - 0.375) < 1e-12

    # Verify Pansera N_k(m) exact integer & cosine formulas for m=2,3,4,5,6,9 and k=2..8
    pansera_ok = True
    for m in [2, 3, 4, 5, 6, 9]:
        for k in range(2, 9):
            s1 = 0
            for r in range(m):
                inner = sum(math.comb(k, j) for j in range(r, k + 1, m))
                s1 += inner * inner
            assert s1 % 2 == 0
            n_int = s1 // 2
            n_cos = sum((2.0 + 2.0 * math.cos(2.0 * math.pi * l / m)) ** k for l in range(m)) / (2.0 * m)
            assert abs(n_int - n_cos) < 1e-8
            if m > k:
                assert n_int == math.comb(2 * k, k) // 2

    return {
        "H8_ranks_p_b_pb_e": [rp, rb, rpb, re],
        "H8_eDe_dim": dim_eDe,
        "H8_max_comm": round(max_comm, 6),
        "Pansera_m2_to_9_k2_to_8_verified": pansera_ok,
    }


def pauli_propagate_circuit(n_qubits, gates, noise_params):
    """Exact depolarizing Pauli-channel propagation (Heisenberg picture) for Clifford circuits.
    gates: list of tuples ('H', q), ('S', q), ('Sdg', q), ('X', q), ('Z', q), ('CNOT', c, t), ('CZ', a, b).
    noise_params: (e1, e2, b_ro). Returns function evaluating noisy <P> on |0...0> for any Pauli word.
    """
    e1, e2, b_ro = noise_params
    f1 = 1.0 - (4.0 / 3.0) * e1
    f2 = 1.0 - (16.0 / 15.0) * e2

    def eval_word(x_bits, z_bits, n_meas_z):
        # Start with readout attenuation (1 - 2b)^{n_meas_z}
        amp = (1.0 - 2.0 * b_ro) ** n_meas_z
        sign = 1
        x = x_bits
        z = z_bits
        # Reverse order: U^\dagger P U
        for g in reversed(gates):
            kind = g[0]
            if kind in ("H", "S", "Sdg", "X", "Z"):
                q = g[1]
                bq = 1 << q
                xq = (x >> q) & 1
                zq = (z >> q) & 1
                if xq or zq:
                    amp *= f1
                    if kind == "H":
                        if xq and zq:
                            sign = -sign
                        x = (x & ~bq) | (zq << q)
                        z = (z & ~bq) | (xq << q)
                    elif kind == "S":
                        # S^\dagger X S = -Y, S^\dagger Y S = +X, S^\dagger Z S = Z
                        if xq and not zq:
                            sign = -sign
                            z |= bq
                        elif xq and zq:
                            z &= ~bq
                    elif kind == "Sdg":
                        # S X S^\dagger = +Y, S Y S^\dagger = -X
                        if xq and not zq:
                            z |= bq
                        elif xq and zq:
                            sign = -sign
                            z &= ~bq
                    elif kind == "X":
                        if zq:
                            sign = -sign
                    elif kind == "Z":
                        if xq:
                            sign = -sign
            elif kind == "CNOT":
                c, t = g[1], g[2]
                xc, zc = (x >> c) & 1, (z >> c) & 1
                xt, zt = (x >> t) & 1, (z >> t) & 1
                if xc or zc or xt or zt:
                    amp *= f2
                    p_c = (xc << 1) | zc  # 0:I, 1:Z, 2:X, 3:Y
                    p_t = (xt << 1) | zt
                    tbl = {
                        (0, 0): (0, 0, 1), (0, 1): (1, 1, 1), (0, 2): (0, 2, 1), (0, 3): (1, 3, 1),
                        (1, 0): (1, 0, 1), (1, 1): (0, 1, 1), (1, 2): (1, 2, 1), (1, 3): (0, 3, 1),
                        (2, 0): (2, 2, 1), (2, 1): (3, 3, -1), (2, 2): (2, 0, 1), (2, 3): (3, 1, 1),
                        (3, 0): (3, 2, 1), (3, 1): (2, 3, 1), (3, 2): (3, 0, 1), (3, 3): (2, 1, -1),
                    }
                    npc, npt, sgn = tbl[(p_c, p_t)]
                    sign *= sgn
                    x = (x & ~(1 << c) & ~(1 << t)) | (((npc >> 1) & 1) << c) | (((npt >> 1) & 1) << t)
                    z = (z & ~(1 << c) & ~(1 << t)) | ((npc & 1) << c) | ((npt & 1) << t)
            elif kind == "CZ":
                a, b = g[1], g[2]
                xa, za = (x >> a) & 1, (z >> a) & 1
                xb, zb = (x >> b) & 1, (z >> b) & 1
                if xa or za or xb or zb:
                    amp *= f2
                    pa = (xa << 1) | za
                    pb = (xb << 1) | zb
                    tbl = {
                        (0, 0): (0, 0, 1), (0, 1): (0, 1, 1), (0, 2): (1, 2, 1), (0, 3): (1, 3, 1),
                        (1, 0): (1, 0, 1), (1, 1): (1, 1, 1), (1, 2): (0, 2, 1), (1, 3): (0, 3, 1),
                        (2, 0): (2, 1, 1), (2, 1): (2, 0, 1), (2, 2): (3, 3, 1), (2, 3): (3, 2, -1),
                        (3, 0): (3, 1, 1), (3, 1): (3, 0, 1), (3, 2): (2, 3, -1), (3, 3): (2, 2, 1),
                    }
                    npa, npb, sgn = tbl[(pa, pb)]
                    sign *= sgn
                    x = (x & ~(1 << a) & ~(1 << b)) | (((npa >> 1) & 1) << a) | (((npb >> 1) & 1) << b)
                    z = (z & ~(1 << a) & ~(1 << b)) | ((npa & 1) << a) | ((npb & 1) << b)
        if x != 0:
            return 0.0
        return sign * amp

    return eval_word


def cnot_cz(c, t):
    return [("H", t), ("CZ", c, t), ("H", t)]


def swap_cz(a, b):
    return cnot_cz(a, b) + cnot_cz(b, a) + cnot_cz(a, b)


def simulate_protocols():
    """Simulate all three hardware protocols in Section 5.2."""
    devs = {
        "ideal": (0.0, 0.0, 0.0),
        "transmon": (0.00035, 0.002, 0.008),
        "atom": (0.0008, 0.005, 0.015),
    }

    # 1. Physical star: 8 parallel 3-qubit chains, T=(12) followed by S=(01) on initial (0,1) -> (1,2)
    star_res = {}
    for dname, npar in devs.items():
        # Single chain starting at bit 0 (X on 0), then swap(1,2), swap(0,1)
        g_A_ST = [("X", 0)] + swap_cz(1, 2) + swap_cz(0, 1)
        g_B_ST = [("X", 1)] + swap_cz(1, 2) + swap_cz(0, 1)
        evA = pauli_propagate_circuit(3, g_A_ST, npar)
        evB = pauli_propagate_circuit(3, g_B_ST, npar)
        def probs_3(ev):
            out = {}
            for bits in range(8):
                p = 0.0
                for mask in range(8):
                    sgn = 1.0
                    cnt = 0
                    for q in range(3):
                        if (mask >> q) & 1:
                            cnt += 1
                            if (bits >> q) & 1:
                                sgn = -sgn
                    p += sgn * ev(0, mask, cnt)
                out[bits] = p / 8.0
            return out
        pA = probs_3(evA)
        pB = probs_3(evB)
        # Valid edge output (a, b) has distinct single-excitation positions in {0,1,2}
        # bits = 1<<pos: pos 0 -> 1, pos 1 -> 2, pos 2 -> 4
        p_edge_correct = pA[1 << 1] * pB[1 << 2]
        p_edge_opp = pA[1 << 2] * pB[1 << 0]
        p_edge_valid = sum(pA[1 << a] * pB[1 << b] for a in range(3) for b in range(3) if a != b)
        # 4 independent edges
        all_corr = p_edge_correct ** 4
        all_opp = p_edge_opp ** 4
        all_valid = p_edge_valid ** 4
        any_invalid = 1.0 - all_valid
        other_valid = all_valid - all_corr - all_opp
        star_res[dname] = {
            "all_correct": round(all_corr, 4),
            "all_opposite": round(all_opp, 6),
            "other_valid": round(other_valid, 4),
            "any_invalid": round(any_invalid, 4),
        }

    # 2. Four-qubit invariant-space return, ell = 1..25, theta = 0 and pi
    # Data qubits on line: 0, 1, ell+1, ell+2 (total n = ell+3)
    return_res = {dname: {"ell": [], "p0": [], "ppi": []} for dname in devs}
    for ell in range(1, 26):
        n = ell + 3
        q0, q1, q2, q3 = 0, 1, ell + 1, ell + 2
        for theta_name, is_pi in [("p0", False), ("ppi", True)]:
            gates = []
            # Prepare Bell pairs (q0,q1) and (q2,q3)
            gates += [("H", q0)] + cnot_cz(q0, q1)
            gates += [("H", q2)] + cnot_cz(q2, q3)
            # Route wire q1 right by ell-1 swaps to position ell (adjacent to q2 = ell+1)
            for j in range(1, ell):
                gates += swap_cz(j, j + 1)
            # Now logical 2 is at ell, logical 3 is at ell+1
            u, v = ell, ell + 1
            # Undo Bell prep on (u,v): CNOT(u,v) then H(u)
            gates += cnot_cz(u, v) + [("H", u)]
            # Flip both bits
            gates += [("X", u), ("X", v)]
            # Phase |11> by theta using P(theta/2) on both, CNOT(u,v), P(-theta/2) on v, CNOT(u,v)
            if is_pi:
                # theta = pi => P(pi/2)=S, P(-pi/2)=Sdg
                gates += [("S", u), ("S", v)] + cnot_cz(u, v) + [("Sdg", v)] + cnot_cz(u, v)
            else:
                # Retain both CNOTs at zero phase!
                gates += cnot_cz(u, v) + cnot_cz(u, v)
            # Undo flips, redo Bell prep, reverse route, decode
            gates += [("X", u), ("X", v)]
            gates += [("H", u)] + cnot_cz(u, v)
            for j in range(ell - 1, 0, -1):
                gates += swap_cz(j, j + 1)
            gates += cnot_cz(q0, q1) + [("H", q0)]
            gates += cnot_cz(q2, q3) + [("H", q2)]

            data_qs = [q0, q1, q2, q3]
            for dname, npar in devs.items():
                ev = pauli_propagate_circuit(n, gates, npar)
                # Return probability of four data zeros: (1/16) sum_{mask in 0..15} <Z_mask>
                prob = 0.0
                for mask in range(16):
                    zbits = 0
                    cnt = 0
                    for bit_i, q in enumerate(data_qs):
                        if (mask >> bit_i) & 1:
                            zbits |= (1 << q)
                            cnt += 1
                    prob += ev(0, zbits, cnt)
                prob /= 16.0
                if theta_name == "p0":
                    return_res[dname]["ell"].append(ell)
                    return_res[dname]["p0"].append(prob)
                else:
                    return_res[dname]["ppi"].append(prob)

    assert abs(return_res["ideal"]["p0"][0] - 1.0) < 1e-12
    assert abs(return_res["ideal"]["ppi"][0] - 0.25) < 1e-12
    assert abs(return_res["ideal"]["p0"][8] - 1.0) < 1e-12
    assert abs(return_res["ideal"]["ppi"][8] - 0.25) < 1e-12

    # 3. Encoded magnetic transfer, n = 4, 6, 8, 10, 12
    mag_res = {dname: {"n": [], "pZ_cross": [], "pX_cross": [], "pZ_align": []} for dname in devs}
    for n in [4, 6, 8, 10, 12]:
        # Qubits 0..n-1 (corresponding to 1..n in paper)
        prep = [("H", 0)]
        for j in range(n - 1):
            prep += cnot_cz(j, j + 1)
        R_g = [("H", 0), ("H", 1)] + cnot_cz(0, 1) + [("S", 1)] + cnot_cz(0, 1) + [("H", 0), ("H", 1)]
        Rdag_g = [("H", 0), ("H", 1)] + cnot_cz(0, 1) + [("Sdg", 1)] + cnot_cz(0, 1) + [("H", 0), ("H", 1)]
        # Z = S^2
        V_cross = [("S", 1), ("S", 1), ("S", 2), ("S", 2)]
        V_align = [("S", 0), ("S", 0), ("S", 1), ("S", 1)]
        g_cross = prep + R_g + V_cross + Rdag_g
        g_align = prep + R_g + V_align + Rdag_g
        g_cross_X = g_cross + [("H", j) for j in range(n)]

        target_cross = 0b11  # qubits 0,1 = 1, rest 0 (and bitwise complement)
        target_align = 0     # all 0 (and all 1)
        for dname, npar in devs.items():
            ev_c = pauli_propagate_circuit(n, g_cross, npar)
            ev_a = pauli_propagate_circuit(n, g_align, npar)
            ev_x = pauli_propagate_circuit(n, g_cross_X, npar)
            # Sum over all even-weight Z masks: P(a) + P(~a) = 2^{1-n} sum_{wt(m) even} (-1)^{m.a} <Z_m>
            pZc = 0.0
            pZa = 0.0
            for mask in range(1 << n):
                wt = mask.bit_count()
                if wt % 2 == 0:
                    val_c = ev_c(0, mask, wt)
                    val_a = ev_a(0, mask, wt)
                    sgn_c = -1.0 if (mask & target_cross).bit_count() % 2 == 1 else 1.0
                    pZc += sgn_c * val_c
                    pZa += val_a
            pZc /= (1 << (n - 1))
            pZa /= (1 << (n - 1))
            # Even X parity = (1 + <Z^{otimes n}> after final Hadamards)/2
            pXc = 0.5 * (1.0 + ev_x(0, (1 << n) - 1, n))
            mag_res[dname]["n"].append(n)
            mag_res[dname]["pZ_cross"].append(pZc)
            mag_res[dname]["pX_cross"].append(pXc)
            mag_res[dname]["pZ_align"].append(pZa)

    assert abs(mag_res["ideal"]["pZ_cross"][0] - 1.0) < 1e-12
    assert abs(mag_res["ideal"]["pX_cross"][0] - 1.0) < 1e-12
    assert abs(mag_res["ideal"]["pZ_align"][0] - 1.0) < 1e-12

    return star_res, return_res, mag_res


def make_all_figures(fig_dir, star_res, return_res, mag_res):
    # Figure 1: Punctured rectangle schematic + exponential block sizes (S_3 electric vs H_8 magnetic vs Pansera m=3)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))
    # Schematic rectangle R
    ax1.set_xlim(-0.5, 10.5)
    ax1.set_ylim(-0.5, 4.5)
    for x in range(11):
        ax1.plot([x, x], [0, 4], color="#cbd5e0", lw=0.7, zorder=1)
    for y in range(5):
        ax1.plot([0, 10], [y, y], color="#cbd5e0", lw=0.7, zorder=1)
    ax1.plot([0, 10, 10, 0, 0], [0, 0, 4, 4, 0], color="#1a365d", lw=2.0, zorder=2)
    marks = [(2, 2), (4, 2), (6, 2), (8, 2)]
    for mx, my in marks:
        ax1.scatter([mx], [my], s=65, color="#c53030", zorder=5)
    ax1.scatter([0], [0], s=70, marker="s", color="#1a365d", zorder=5)
    ax1.text(0.15, -0.35, r"root $o$", fontsize=11.2, color="black")
    # Three orange local boxes J: marked, empty, boundary
    for (x0, y0, w, h, lbl) in [
        (1.6, 1.6, 0.8, 0.8, "marked"),
        (4.6, 2.7, 0.8, 0.8, "empty"),
        (9.5, 1.6, 0.9, 0.8, "boundary"),
    ]:
        rect = plt.Rectangle((x0, y0), w, h, facecolor="#ed8936", alpha=0.35, edgecolor="#dd6b20", lw=1.6, zorder=4)
        ax1.add_patch(rect)
        ax1.text(x0 + w / 2, y0 + h + 0.12, lbl, ha="center", va="bottom", fontsize=11.0, color="black")
    ax1.set_xticks([]); ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_visible(False)
    ax1.set_title(r"(a) Punctured rectangle $R$ and three box positions")

    ks = np.arange(2, 9)
    m_s3 = [(4 ** int(k) + 2) // 6 for k in ks]
    n_h8 = [2 ** (2 * int(k) - 2) for k in ks]
    n_p4 = [sum(sum(math.comb(int(k), j) for j in range(r, int(k) + 1, 4)) ** 2 for r in range(4)) // 2 for k in ks]
    ax2.semilogy(2 * ks, n_h8, "s--", color="#c53030", lw=1.9, label=r"$H_8$ magnetic $N_k=2^{2k-2}$")
    ax2.semilogy(2 * ks, m_s3, "o-", color="#1a365d", lw=1.9, label=r"$S_3$ electric $m_k = N_k(3)$")
    ax2.semilogy(2 * ks, n_p4, "^:", color="#2f855a", lw=1.9, label=r"Pansera ($m=4$) magnetic $N_k(4)$")
    ax2.set_xlabel(r"Number of punctures $2k$")
    ax2.set_ylabel(r"Commutant matrix block size")
    ax2.set_title(r"(b) Exponential local commutant block growth")
    ax2.set_ylim(2, 8e4)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=10.5)
    ax2.grid(alpha=0.22, which="both")
    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_matrix_blocks.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig1_matrix_blocks.png", bbox_inches="tight", dpi=220)
    plt.close(fig)

    # Figure 2: 24-qubit S_3 physical star bar chart
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    cats = ["All 4 correct", "Opposite order", "Other valid", "Any invalid"]
    x = np.arange(len(cats))
    w = 0.25
    for idx, (dname, col, hatch, lbl) in enumerate([
        ("ideal", "#4a5568", "", "Ideal"),
        ("transmon", "#1a365d", "//", "Transmon"),
        ("atom", "#c53030", "..", "Neutral atom"),
    ]):
        r = star_res[dname]
        vals = [r["all_correct"], r["all_opposite"], r["other_valid"], r["any_invalid"]]
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, color=col, alpha=0.85, hatch=hatch, edgecolor="black", lw=0.6, label=lbl)
        if dname != "ideal":
            # 95% binomial prediction interval for 4096 shots on all_correct
            p0 = vals[0]
            lo = binom.ppf(0.025, 4096, p0) / 4096.0
            hi = binom.ppf(0.975, 4096, p0) / 4096.0
            ax.errorbar([x[0] + (idx - 1) * w], [p0], yerr=[[p0 - lo], [hi - p0]], fmt="none", ecolor="black", capsize=3, lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Outcome fraction (4,096 shots)")
    ax.set_title(r"24-qubit $S_3$ physical star ($ST$ vs $TS$ noncommutativity forecast)")
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.22)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_physical_star.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig2_physical_star.png", bbox_inches="tight", dpi=220)
    plt.close(fig)

    # Figure 3: Four-qubit invariant-space return vs routing length ell=1..25
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ells = return_res["transmon"]["ell"]
    ax.axhline(1.0, color="#4a5568", ls=":", lw=1.1, label=r"Ideal ($\theta=0,\pi$)")
    ax.axhline(0.25, color="#4a5568", ls=":", lw=1.1)
    for dname, col, lbl in [("transmon", "#1a365d", "Transmon"), ("atom", "#c53030", "Neutral atom")]:
        p0 = np.array(return_res[dname]["p0"])
        ppi = np.array(return_res[dname]["ppi"])
        ax.plot(ells, p0, "o-", color=col, ms=3.2, lw=1.7, label=rf"{lbl} ($\theta=0$)")
        ax.plot(ells, ppi, "s--", color=col, ms=3.0, lw=1.4, label=rf"{lbl} ($\theta=\pi$)")
        # 95% binomial bands (4096 shots)
        se0 = 1.96 * np.sqrt(p0 * (1 - p0) / 4096.0)
        sepi = 1.96 * np.sqrt(ppi * (1 - ppi) / 4096.0)
        ax.fill_between(ells, p0 - se0, p0 + se0, color=col, alpha=0.14)
        ax.fill_between(ells, ppi - sepi, ppi + sepi, color=col, alpha=0.14)
    ax.set_xlabel(r"Routing length $\ell$")
    ax.set_ylabel(r"Four-zero return probability")
    ax.set_title(r"Four-qubit $S_3$ column-invariant return protocol ($\ell=1\dots 25$)")
    ax.set_xlim(1, 25)
    ax.set_ylim(0.0, 1.06)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.40), frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=10.2, ncol=2)
    ax.grid(alpha=0.22)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_return_protocol.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig3_return_protocol.png", bbox_inches="tight", dpi=220)
    plt.close(fig)

    # Figure 4: Encoded H_8 magnetic transfer (n = 4..12)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))
    # Panel (a): Directly compute 4x4 matrix R^* V R on the 4 orbit vectors of C^{16}
    I2 = np.eye(2, dtype=complex)
    X1 = np.array([[0, 1], [1, 0]], dtype=complex)
    Z1 = np.array([[1, 0], [0, -1]], dtype=complex)
    def kron4(A, B, C, D):
        return np.kron(np.kron(A, B), np.kron(C, D))
    X1X2 = kron4(X1, X1, I2, I2)
    R_op = (np.eye(16, dtype=complex) - 1j * X1X2) / math.sqrt(2.0)
    V_op = kron4(I2, Z1, Z1, I2)
    M_op = R_op.conj().T @ V_op @ R_op
    orbit_reps = [0b0000, 0b1100, 0b1010, 0b1001]
    basis_vecs = np.zeros((16, 4), dtype=complex)
    for idx, b in enumerate(orbit_reps):
        basis_vecs[b, idx] = 1.0 / math.sqrt(2.0)
        basis_vecs[b ^ 0b1111, idx] = 1.0 / math.sqrt(2.0)
    T_complex = basis_vecs.conj().T @ M_op @ basis_vecs
    T_cross = np.abs(T_complex)
    im = ax1.imshow(T_cross, cmap="Blues", vmin=0, vmax=2.4)
    orbits = [r"$0000$", r"$1100$", r"$1010$", r"$1001$"]
    ax1.set_xticks(range(4)); ax1.set_xticklabels(orbits)
    ax1.set_yticks(range(4)); ax1.set_yticklabels(orbits)
    for i in range(4):
        for j in range(4):
            ax1.text(j, i, f"{int(round(T_cross[i,j]))}", ha="center", va="center",
                     color="black", fontsize=12.0)
    ax1.set_xlabel("Output orbit representative")
    ax1.set_ylabel("Input orbit representative")
    ax1.set_title(r"(a) Transfer moduli $|R^*VR|$ ($H_8$)")

    ns = mag_res["transmon"]["n"]
    for dname, col, lbl in [("transmon", "#1a365d", "Transmon"), ("atom", "#c53030", "Neutral atom")]:
        pZ = np.array(mag_res[dname]["pZ_cross"])
        pX = np.array(mag_res[dname]["pX_cross"])
        ax2.plot(ns, pZ, "o-", color=col, lw=1.7, label=rf"{lbl} target pair $p_Z$")
        ax2.plot(ns, pX, "s--", color=col, lw=1.5, label=rf"{lbl} even parity $p_X$")
    ax2.set_xlabel(r"Encoded magnetic punctures $n = 2k$")
    ax2.set_ylabel(r"Readout fraction (4,096 shots)")
    ax2.set_title(r"(b) Crossed-channel readout vs number of marks")
    ax2.set_xticks(ns)
    ax2.set_ylim(0.55, 1.02)
    ax2.legend(loc="lower left", frameon=False, fontsize=10.5)
    ax2.grid(alpha=0.22)
    plt.tight_layout(w_pad=2.8)
    fig.savefig(fig_dir / "fig4_magnetic.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig4_magnetic.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def main():
    setup_style()
    root = pathlib.Path(__file__).resolve().parent.parent
    fig_dir = root / "tex" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    res["s3"] = verify_s3()
    res["spiral_gates"] = verify_spiral_gate_counts(6)
    res["h8_pansera"] = verify_h8_and_pansera()
    star_res, return_res, mag_res = simulate_protocols()
    make_all_figures(fig_dir, star_res, return_res, mag_res)

    def ci95(p):
        return [round(float(binom.ppf(0.025, 4096, p)) / 4096.0, 3),
                round(float(binom.ppf(0.975, 4096, p)) / 4096.0, 3)]

    res["star"] = star_res
    res["return_highlights"] = {
        f"{d}_ell{ell}": {
            "p0": round(return_res[d]["p0"][ell - 1], 3),
            "p0_ci": ci95(return_res[d]["p0"][ell - 1]),
            "ppi": round(return_res[d]["ppi"][ell - 1], 3),
            "ppi_ci": ci95(return_res[d]["ppi"][ell - 1]),
        }
        for d in ("transmon", "atom") for ell in (1, 9)
    }
    res["magnetic_highlights"] = {
        f"{d}_n{n}": {
            "pZ": round(mag_res[d]["pZ_cross"][idx], 3),
            "pZ_ci": ci95(mag_res[d]["pZ_cross"][idx]),
            "pX": round(mag_res[d]["pX_cross"][idx], 3),
            "pX_ci": ci95(mag_res[d]["pX_cross"][idx]),
        }
        for d in ("transmon", "atom") for idx, n in [(0, 4), (4, 12)]
    }
    (root / "code" / "verification_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
