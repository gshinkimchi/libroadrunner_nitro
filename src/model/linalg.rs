//! Linear algebra: conservation analysis (RREF of N^T), dense LU with partial pivoting, and the
//! static-pattern sparse LU the integrators factor every Newton matrix with.
use super::*;
use rayon::prelude::*;

/// Conservation over the first `rows` states (RREF of N^T, pivot columns independent) and the
/// reduced residual/Jacobian maps for the entries `nz` (derivatives w.r.t. states >= rows dropped).
pub(super) fn conservation(stoich: &[f64], nx: usize, nv: usize, rows: usize, vol: &[f64], nz: &[(u32, u32, f64)],
                jac: &[(u32, u32)]) -> Cons {
    let tol = 1e-9 * stoich.iter().fold(1.0f64, |m, x| m.max(x.abs()));
    let used: Vec<bool> = (0..nv).map(|j| nz.iter().any(|e| e.1 as usize == j)).collect();
    let mut a: Vec<f64> = (0..nv * rows).map(|t| if used[t / rows] { stoich[(t % rows) * nv + t / rows] } else { 0.0 }).collect();
    let (mut indep, mut dep, mut row) = (vec![], vec![], 0);
    for c in 0..rows {
        let p = (row..nv).max_by(|&x, &y| a[x * rows + c].abs().total_cmp(&a[y * rows + c].abs()));
        match p {
            Some(p) if a[p * rows + c].abs() > tol => {
                for j in 0..rows { a.swap(row * rows + j, p * rows + j); }
                let inv = 1.0 / a[row * rows + c];
                for j in 0..rows { a[row * rows + j] *= inv; }
                for r in 0..nv {
                    let m = a[r * rows + c];
                    if r != row && m != 0.0 { for j in 0..rows { a[r * rows + j] -= m * a[row * rows + j]; } }
                }
                indep.push(c);
                row += 1;
            }
            _ => dep.push(c),
        }
    }
    let ni = indep.len();
    let mut l0 = vec![0.0; dep.len() * ni];
    for (di, &d) in dep.iter().enumerate() {
        for b in 0..ni {
            let x = a[b * rows + d];
            l0[di * ni + b] = if x.abs() < 1e-12 { 0.0 } else { x };
        }
    }
    let lc: Vec<Vec<(u32, f64)>> = dep.iter().enumerate().map(|(di, &d)| (0..ni)
        .filter(|&b| l0[di * ni + b] != 0.0)
        .map(|b| (b as u32, l0[di * ni + b] * vol[indep[b]] / vol[d])).collect()).collect();
    let mut pos = vec![None; nx];
    for (b, &i) in indep.iter().enumerate() { pos[i] = Some((true, b)); }
    for (d, &i) in dep.iter().enumerate() { pos[i] = Some((false, d)); }
    let (mut nzr, mut jred) = (vec![], vec![]);
    for &(i, j, c) in nz {
        let Some((true, a_)) = pos[i as usize] else { continue };
        nzr.push((a_ as u32, j, c));
        for (e, &(_, k)) in jac.iter().enumerate().filter(|(_, &(jj, _))| jj == j) {
            match pos[k as usize] {
                Some((true, b)) => jred.push((a_ as u32 * ni as u32 + b as u32, e as u32, c)),
                Some((false, d)) => for &(b, l) in &lc[d] { jred.push((a_ as u32 * ni as u32 + b, e as u32, c * l)) },
                None => {}
            }
        }
    }
    Cons { indep, dep, l0, lc, nzr, jred }
}

// ---------------------------------------------------------------- block triangular form

/// Block lower triangular order of a square sparsity pattern (`entries`: dense positions i * n + k, row i
/// depending on column k): the strongly connected components (Tarjan, iterative), each after every component it
/// depends on. Returns (order: permuted position -> index, block end: per permuted position, the end of its block).
pub(super) fn btf_order(n: usize, entries: impl Iterator<Item = usize>) -> (Vec<u32>, Vec<u32>) {
    let mut adj = vec![vec![]; n];
    for d in entries { let (i, k) = (d / n, d % n); if i != k { adj[i].push(k); } }
    let (mut index, mut low, mut on) = (vec![usize::MAX; n], vec![0; n], vec![false; n]);
    let (mut stack, mut order, mut end, mut next) = (vec![], Vec::with_capacity(n), vec![0u32; n], 0);
    for root in 0..n {
        if index[root] != usize::MAX { continue; }
        let mut call = vec![(root, 0usize)]; // (node, next edge)
        index[root] = next; low[root] = next; next += 1; stack.push(root); on[root] = true;
        while let Some(&mut (v, ref mut e)) = call.last_mut() {
            if *e < adj[v].len() {
                let w = adj[v][*e];
                *e += 1;
                if index[w] == usize::MAX {
                    index[w] = next; low[w] = next; next += 1; stack.push(w); on[w] = true;
                    call.push((w, 0));
                } else if on[w] {
                    low[v] = low[v].min(index[w]);
                }
                continue;
            }
            call.pop();
            if let Some(&(u, _)) = call.last() { low[u] = low[u].min(low[v]); }
            if low[v] == index[v] { // v roots a component: emitted after all it depends on
                let start = order.len();
                loop {
                    let w = stack.pop().unwrap();
                    on[w] = false;
                    order.push(w as u32);
                    if w == v { break; }
                }
                for p in start..order.len() { end[p] = order.len() as u32; }
            }
        }
    }
    (order, end)
}

/// Dense LU of A (row-major n x n, original order) for `sparse_solve`, in block triangular order (of A's nonzero
/// entries) with partial pivoting confined to each block: rows of different blocks never mix, so an equation that does not depend on the
/// others (a decoupled species whose correction is exactly 0) still solves exactly. Pivoting across blocks let
/// rounding seed such a species at 1e-39, which a positive feedback loop then amplified (BIOMD0000000338: contact
/// activator CA, held at 0 by libroadrunner and COPASI, activated factor XII). `a` is overwritten; `piv` gets
/// LAPACK-style swaps and lo/up the factors, all in original indices.
pub(super) fn lu_btf(a: &mut [f64], n: usize, piv: &mut [usize], lo: &mut Vec<(u32, u32, f64)>, up: &mut Vec<(u32, u32, f64)>) -> bool {
    // the blocks of the entries that are nonzero now, not of the structural pattern: at K = XIIa = 0 the rate laws
    // that couple K and XIIa to XII and Pk have zero derivatives, and only then do K and XIIa form a block of
    // their own whose correction (zero right-hand side) stays exactly 0
    let (ord, bend) = btf_order(n, (0..n * n).filter(|&d| a[d] != 0.0));
    let src = a[..n * n].to_vec();
    for i in 0..n { for j in 0..n { a[i * n + j] = src[ord[i] as usize * n + ord[j] as usize]; } }
    let mut rowp: Vec<usize> = (0..n).collect(); // permuted position -> permuted row now there
    for c in 0..n {
        let (mut p, mut best) = (c, a[c * n + c].abs());
        for r in c + 1..bend[c] as usize {
            let x = a[r * n + c].abs();
            if x > best { best = x; p = r; }
        }
        if !(best > 0.0) { return false; }
        if p != c { for j in 0..n { a.swap(c * n + j, p * n + j); } rowp.swap(c, p); }
        let inv = 1.0 / a[c * n + c];
        let (top, bot) = a.split_at_mut((c + 1) * n);
        let prow = &top[c * n + c + 1..c * n + n];
        for r in 0..n - c - 1 {
            let row = &mut bot[r * n..r * n + n];
            let m = row[c] * inv;
            row[c] = m;
            if m != 0.0 { for (x, &y) in row[c + 1..].iter_mut().zip(prow) { *x -= m * y; } }
        }
    }
    // the right-hand side in original indices: position c of the factored system takes b[ord[rowp[c]]] and its
    // solution is x[ord[c]]; LAPACK-style swaps in natural order realise b'[ord[c]] = b[ord[rowp[c]]]
    let mut want = vec![0usize; n]; // want[label]: label whose value belongs there
    for c in 0..n { want[ord[c] as usize] = ord[rowp[c]] as usize; }
    let (mut at, mut loc): (Vec<usize>, Vec<usize>) = ((0..n).collect(), (0..n).collect()); // at[pos]: value; loc[value]: pos
    for x in 0..n {
        let y = loc[want[x]];
        piv[x] = y;
        if y != x { let (vx, vy) = (at[x], at[y]); at.swap(x, y); loc[vx] = y; loc[vy] = x; }
    }
    lo.clear();
    up.clear();
    for i in 0..n {
        for k in 0..i { let x = a[i * n + k]; if x != 0.0 { lo.push((ord[i], ord[k], x)); } }
    }
    for i in (0..n).rev() {
        for k in i + 1..n { let x = a[i * n + k]; if x != 0.0 { up.push((ord[i], ord[k], x)); } }
        up.push((ord[i], ord[i], 1.0 / a[i * n + i]));
    }
    true
}

// ---------------------------------------------------------------- dense LU (row-major, in place)

pub(super) fn lu(a: &mut [f64], n: usize, piv: &mut [usize], rel_tol: f64) -> bool {
    let tol = if rel_tol > 0.0 { rel_tol * a[..n * n].iter().fold(0.0f64, |m, x| m.max(x.abs())) } else { 0.0 };
    for c in 0..n {
        let mut p = c;
        let mut best = a[c * n + c].abs();
        for r in c + 1..n {
            let x = a[r * n + c].abs();
            if x > best { best = x; p = r; }
        }
        if !(best > tol) { return false; }
        piv[c] = p;
        if p != c { for j in 0..n { a.swap(c * n + j, p * n + j); } }
        let inv = 1.0 / a[c * n + c];
        let (top, bot) = a.split_at_mut((c + 1) * n);
        let prow = &top[c * n + c + 1..c * n + n];
        for r in 0..n - c - 1 {
            let row = &mut bot[r * n..r * n + n];
            let m = row[c] * inv;
            if m != 0.0 {
                row[c] = m;
                for (x, &y) in row[c + 1..].iter_mut().zip(prow) { *x -= m * y; }
            } else { row[c] = 0.0; }
        }
    }
    true
}

/// Solve A X = B for B row-major n x m (m right-hand sides), in place.
pub(super) fn lu_solve(a: &[f64], n: usize, piv: &[usize], b: &mut [f64], m: usize) {
    for c in 0..n {
        if piv[c] != c { for j in 0..m { b.swap(c * m + j, piv[c] * m + j); } }
    }
    for i in 1..n {
        let (top, rest) = b.split_at_mut(i * m);
        let bi = &mut rest[..m];
        for k in 0..i {
            let l = a[i * n + k];
            if l != 0.0 { for (x, &y) in bi.iter_mut().zip(&top[k * m..k * m + m]) { *x -= l * y; } }
        }
    }
    for i in (0..n).rev() {
        let (top, rest) = b.split_at_mut((i + 1) * m);
        let bi = &mut top[i * m..];
        for k in i + 1..n {
            let u = a[i * n + k];
            if u != 0.0 { for (x, &y) in bi.iter_mut().zip(&rest[(k - i - 1) * m..(k - i) * m]) { *x -= u * y; } }
        }
        let d = 1.0 / a[i * n + i];
        for x in bi.iter_mut() { *x *= d; }
    }
}

/// `lu_solve` for many right-hand sides (MCA): blocks of columns solved in parallel. Columns are independent, so
/// every entry sees the same operations as in one `lu_solve`.
pub(super) fn lu_solve_par(a: &[f64], n: usize, piv: &[usize], b: &mut [f64], m: usize) {
    const B: usize = 64;
    if m <= B || n * n * m < 1 << 24 { return lu_solve(a, n, piv, b, m); }
    let starts: Vec<usize> = (0..m).step_by(B).collect();
    let blocks: Vec<Vec<f64>> = starts.par_iter().map(|&j0| {
        let w = B.min(m - j0);
        let mut x: Vec<f64> = (0..n).flat_map(|i| b[i * m + j0..i * m + j0 + w].iter().copied()).collect();
        lu_solve(a, n, piv, &mut x, w);
        x
    }).collect();
    for (&j0, x) in starts.iter().zip(&blocks) {
        let w = B.min(m - j0);
        for i in 0..n { b[i * m + j0..i * m + j0 + w].copy_from_slice(&x[i * w..(i + 1) * w]); }
    }
}

/// Static-pattern LU of I/(h gamma) - J (no pivoting): symbolic fill computed once per model.
#[derive(Default)]
/// Values live packed in the first nnz slots of the matrix buffer (row-major in elimination order); every index
/// below is a packed one, precomputed, so the factor streams through short index lists.
pub(super) struct SparseLu { jc: Vec<u32>, dc: Vec<u32>, diag: Vec<u32>, lc: Vec<Vec<u32>>, uc: Vec<Vec<u32>>, upd: Vec<u32>,
                  lout: Vec<(u32, u32, u32)>, uout: Vec<(u32, u32, u32)>, nnz: usize }

/// Minimum-degree elimination order of the symmetrized pattern (fill-reducing).
fn min_degree(n: usize, nz: &[bool]) -> Vec<u32> {
    let mut adj: Vec<std::collections::BTreeSet<usize>> = (0..n).map(|i| (0..n).filter(|&j| j != i && (nz[i * n + j] || nz[j * n + i])).collect()).collect();
    let mut done = vec![false; n];
    let mut order = Vec::with_capacity(n);
    for _ in 0..n {
        let v = (0..n).filter(|&i| !done[i]).min_by_key(|&i| adj[i].len()).unwrap();
        done[v] = true;
        order.push(v as u32);
        let nb: Vec<usize> = std::mem::take(&mut adj[v]).into_iter().collect();
        for &a in &nb {
            adj[a].remove(&v);
            for &b in &nb { if a != b { adj[a].insert(b); } }
        }
    }
    order
}

impl SparseLu {
    /// Symbolic LU of P A P^T, P the minimum-degree order; `entries`: the dense positions of the Jacobian entries.
    pub(super) fn new(n: usize, entries: impl Iterator<Item = usize>) -> SparseLu {
        let entries: Vec<usize> = entries.collect();
        let mut orig = vec![false; n * n];
        for &d in &entries { orig[d] = true; }
        let perm = min_degree(n, &orig);
        let mut nz = vec![false; n * n];
        for i in 0..n { for j in 0..n { nz[i * n + j] = i == j || orig[perm[i] as usize * n + perm[j] as usize]; } }
        let (mut lcol, mut urow) = (vec![], vec![]);
        for k in 0..n {
            let rows: Vec<u32> = (k + 1..n).filter(|&i| nz[i * n + k]).map(|i| i as u32).collect();
            let cols: Vec<u32> = (k + 1..n).filter(|&j| nz[k * n + j]).map(|j| j as u32).collect();
            for &i in &rows { for &j in &cols { nz[i as usize * n + j as usize] = true; } }
            lcol.push(rows);
            urow.push(cols);
        }
        // packed index of permuted (i, j); original position -> packed through the inverse permutation
        let mut cix = vec![u32::MAX; n * n];
        let mut nnz = 0u32;
        for q in 0..n * n { if nz[q] { cix[q] = nnz; nnz += 1; } }
        let mut inv = vec![0usize; n];
        for (i, &p) in perm.iter().enumerate() { inv[p as usize] = i; }
        let c = |i: usize, j: usize| cix[i * n + j];
        let co = |d: usize| c(inv[d / n], inv[d % n]);
        let mut sp = SparseLu { nnz: nnz as usize, ..Default::default() };
        sp.jc = entries.iter().map(|&d| co(d)).collect();
        sp.dc = (0..n).map(|i| co(i * n + i)).collect();
        sp.diag = (0..n).map(|k| c(k, k)).collect();
        for k in 0..n {
            sp.lc.push(lcol[k].iter().map(|&i| c(i as usize, k)).collect());
            sp.uc.push(urow[k].iter().map(|&j| c(k, j as usize)).collect());
            for &i in &lcol[k] { sp.upd.extend(urow[k].iter().map(|&j| c(i as usize, j as usize))); }
        }
        let pm = &perm;
        for i in 0..n { for k in 0..i { if nz[i * n + k] { sp.lout.push((pm[i], pm[k], c(i, k))); } } }
        for i in (0..n).rev() {
            sp.uout.extend(urow[i].iter().map(|&j| (pm[i], pm[j as usize], c(i, j as usize))));
            sp.uout.push((pm[i], pm[i], c(i, i)));
        }
        sp
    }

    /// a[..nnz] = fac I - J (packed), J from its entries (d, e, c): J[d] = sum c * jev[e], in `jfull` order.
    pub(super) fn load(&self, a: &mut [f64], jfull: &[(u32, u32, f64)], jev: &[f64], fac: f64) {
        a[..self.nnz].fill(0.0);
        for (&(_, e, c), &q) in jfull.iter().zip(&self.jc) { a[q as usize] -= c * jev[e as usize]; }
        for &q in &self.dc { a[q as usize] += fac; }
    }

    /// Factor the packed matrix (from `load`) in place and emit solve lists as `lu_btf` does. False if a
    /// pivot fails the threshold test |a_kk| > 0.1 max|a_ik| (caller falls back to partial pivoting).
    /// Solve lists use original indices, so `sparse_solve` needs no permutation.
    pub(super) fn factor(&self, a: &mut [f64], lo: &mut Vec<(u32, u32, f64)>, up: &mut Vec<(u32, u32, f64)>) -> bool {
        let a = &mut a[..self.nnz];
        let mut u = 0;
        for (k, (lk, uk)) in self.lc.iter().zip(&self.uc).enumerate() {
            let p = a[self.diag[k] as usize];
            let cmax = lk.iter().fold(0.0f64, |m, &q| m.max(a[q as usize].abs()));
            if !(p.abs() > 0.1 * cmax) { return false; }
            let inv = 1.0 / p;
            for &qi in lk {
                let l = a[qi as usize] * inv;
                a[qi as usize] = l;
                for (&qu, &qt) in uk.iter().zip(&self.upd[u..u + uk.len()]) { a[qt as usize] -= l * a[qu as usize]; }
                u += uk.len();
            }
        }
        lo.clear();
        up.clear();
        lo.extend(self.lout.iter().map(|&(i, k, q)| (i, k, a[q as usize])));
        up.extend(self.uout.iter().map(|&(i, j, q)| (i, j, if i == j { 1.0 / a[q as usize] } else { a[q as usize] })));
        true
    }
}

pub(super) fn sparse_solve(piv: &[usize], lo: &[(u32, u32, f64)], up: &[(u32, u32, f64)], b: &mut [f64]) {
    for (c, &p) in piv.iter().enumerate() { if p != c { b.swap(c, p); } }
    // each row accumulates in a register (entries come row by row, rows in solve order)
    let (mut r, mut acc) = (u32::MAX, 0.0);
    for &(i, k, l) in lo {
        if i != r { if r != u32::MAX { b[r as usize] = acc; } r = i; acc = b[i as usize]; }
        acc -= l * b[k as usize];
    }
    if r != u32::MAX { b[r as usize] = acc; }
    r = u32::MAX;
    for &(i, k, u) in up { // row: off-diagonals, then (i, i, 1/u_ii)
        if i != r { r = i; acc = b[i as usize]; }
        if i == k { b[i as usize] = acc * u } else { acc -= u * b[k as usize] }
    }
}

/// Solve A^T x = b with the factors of A from `lu_btf` or `SparseLu::factor` (A = P^T L U): U^T z = b, L^T y = z,
/// then the row swaps undone. Each list is walked backwards, scattering a finished value into the rows it feeds.
pub(super) fn sparse_solve_t(piv: &[usize], lo: &[(u32, u32, f64)], up: &[(u32, u32, f64)], b: &mut [f64]) {
    // U^T: rows of `up` come in reverse solve order, each its off-diagonals then (i, i, 1/u_ii); backwards, a row's
    // diagonal comes first, finishing b[i], whose multiples then leave the later rows
    for &(i, k, u) in up.iter().rev() {
        if i == k { b[i as usize] *= u } else { b[k as usize] -= u * b[i as usize] }
    }
    // L^T (unit diagonal): rows in solve order, so backwards each row is finished before it feeds earlier ones
    for &(i, k, l) in lo.iter().rev() { b[k as usize] -= l * b[i as usize]; }
    for (c, &p) in piv.iter().enumerate().rev() { if p != c { b.swap(c, p); } }
}

pub(super) fn inf_norm(x: &[f64]) -> f64 { x.iter().fold(0.0f64, |m, v| m.max(v.abs())) }

#[cfg(test)]
mod tests {
    use crate::model::tests::*;

    /// x = A^-1 b through lu_btf + sparse_solve, A row-major n x n with pattern `pat` (dense positions).
    fn solve_btf(a: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
        let (mut m, mut piv, mut lo, mut up) = (a.to_vec(), vec![0; n], vec![], vec![]);
        assert!(super::lu_btf(&mut m, n, &mut piv, &mut lo, &mut up));
        let mut x = b.to_vec();
        super::sparse_solve(&piv, &lo, &up, &mut x);
        x
    }

    #[test]
    fn transposed_solve_inverts_a_transpose() {
        let n = 4;
        let a = [4.0, 1.0, 0.0, 2.0, 0.5, 3.0, 1.0, 0.0, 0.0, 2.0, 5.0, 1.0, 1.0, 0.0, 0.5, 0.3];
        let (mut m, mut piv, mut lo, mut up) = (a.to_vec(), vec![0; n], vec![], vec![]);
        assert!(super::lu_btf(&mut m, n, &mut piv, &mut lo, &mut up));
        let b = [1.0, -2.0, 0.5, 3.0];
        let mut x = b.to_vec();
        super::sparse_solve_t(&piv, &lo, &up, &mut x);
        for j in 0..n {
            let r: f64 = (0..n).map(|i| a[i * n + j] * x[i]).sum();
            assert!((r - b[j]).abs() < 1e-12, "row {j}: {r} vs {}", b[j]);
        }
    }

    #[test]
    fn lu_btf_solves_with_pivoting() {
        // one strongly coupled block with a tiny diagonal (forces row exchanges) feeding a second block
        #[rustfmt::skip]
        let a = [1e-9, 2.0, 0.0, 0.0,
                 3.0,  1e-9, 0.0, 0.0,
                 1.0,  0.0, 1e-8, 5.0,
                 0.0,  4.0, 7.0, 1e-8];
        let x = [1.0, -2.0, 0.5, 3.0];
        let b: Vec<f64> = (0..4).map(|i| (0..4).map(|k| a[i * 4 + k] * x[k]).sum()).collect();
        let y = solve_btf(&a, 4, &b);
        for i in 0..4 { assert!((y[i] - x[i]).abs() < 1e-12 * (1.0 + x[i].abs()), "x[{i}] = {} not {}", y[i], x[i]); }
    }

    #[test]
    fn lu_btf_keeps_a_decoupled_zero_exact() {
        // state 0 depends only on itself (dCA = -k CA); states 1, 2 depend on it with entries 1e6 times larger, so
        // partial pivoting over the whole column would take its pivot from their rows and mix the equations
        #[rustfmt::skip]
        let a = [1.0, 0.0, 0.0,
                 3e6, 0.7, 0.2,
                 2e6, 0.3, 0.9];
        let y = solve_btf(&a, 3, &[0.0, 0.123456789, -0.987654321]);
        assert_eq!(y[0], 0.0);
        let r1 = 0.7 * y[1] + 0.2 * y[2] - 0.123456789;
        assert!(r1.abs() < 1e-14, "residual {r1}");
    }

    #[test]
    fn conservation() {
        let m = moiety();
        // E + ES conserved, P has no reactions -> 2 dependent species
        assert_eq!(m.ni(), 3);
        assert_eq!(m.dep.len(), 2);
        // every dependent row of N equals l0 . NR
        for (d, &i) in m.dep.iter().enumerate() {
            for j in 0..m.nr {
                let r: f64 = (0..m.ni()).map(|b| m.l0[d * m.ni() + b] * m.stoich[m.indep[b] * m.nr + j]).sum();
                assert!((r - m.stoich[i * m.nr + j]).abs() < 1e-12);
            }
        }
    }
}
