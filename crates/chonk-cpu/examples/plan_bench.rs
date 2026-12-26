//! One thread, one expert's W2 (random codes), a twelfth of its groups as in the pool: ns a group with the data in the L1/L2, by share of active columns
use chonk_cpu::cols;
use std::time::Instant;
fn main() {
    let mut s = 7u64;
    let mut r = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as u32 };
    let mut v = vec![0u8; cols::BYTES + 64];
    let o = v.as_ptr().align_offset(64);
    let codes: Vec<u8> = (0..cols::ROWS * cols::COLS / 2).map(|_| r() as u8).collect();
    let exps: Vec<u8> = (0..cols::ROWS * cols::GROUPS).map(|_| 118 + (r() % 4) as u8).collect();
    cols::pack(&codes, &exps, &mut v[o..o + cols::BYTES]).unwrap();
    let w = v[o..].as_ptr();
    for density in [5, 10, 17, 20, 30, 50] {
        let mut a = [0f32; cols::COLS];
        a.iter_mut().for_each(|a| if r() % 100 < density { *a = f32::from_bits(((r() % 1000) as f32 * 0.01 + 0.01).to_bits() & 0xffff0000) });
        let mut p = Box::new(cols::Plan::new());
        let mut y = [0f32; cols::ROWS];
        let (g0, g1) = (32, 42);
        let mut t: Vec<f64> = (0..2000).map(|_| {
            let t = Instant::now();
            p.find(&a, g0, g1);
            for g in g0..g1 { unsafe { p.add(w, &a, g, 0.1, &mut y) } }
            t.elapsed().as_secs_f64() * 1e9 / (g1 - g0) as f64
        }).collect();
        t.sort_by(f64::total_cmp);
        println!("{density:2} % active: {:.1} columns a group, {:.0} ns a group", p.columns() as f64 / 10.0, t[1000]);
    }
}
