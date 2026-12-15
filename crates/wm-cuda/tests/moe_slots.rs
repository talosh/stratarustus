//! P014, L0: Q6_K experts addressed by slot (the streamed pool of branch p40) give the bits that resident tensors give:
//! the decode kernels for 8 routed experts and the grouped kernels of the chunked prompt. Synthetic weights, full-width
//! experts (ff 512), ~1.3 GiB of VRAM.
use wm_cuda::*;

const DIM: usize = 2048;
const FF: usize = 512;
const NE: usize = 256;
const PART: usize = FF * DIM / 256 * 210;

fn bits(v: &DeviceBuffer<f32>, n: usize) -> Vec<u32> {
    v.slice(0, n).to_vec().unwrap().iter().map(|f| f.to_bits()).collect()
}

#[test]
fn slots_equal_resident_tensors() {
    let Some(dev) = gpu_tests_enabled() else { return };
    set_device(dev).unwrap();
    let mut s = 3u64;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    // random Q6_K blocks (finite scale), one tensor each for gate, up, down
    let host: Vec<Vec<u8>> = (0..3)
        .map(|_| {
            let mut b: Vec<u8> = (0..NE * PART / 4).flat_map(|_| (rnd() ^ rnd() << 16).to_le_bytes()).collect();
            b.chunks_exact_mut(210).for_each(|x| {
                let d = 0x1000u16 + x[208] as u16;
                x[208..].copy_from_slice(&d.to_le_bytes());
            });
            q6k_split8(&b)
        })
        .collect();
    let res: Vec<DeviceBuffer<u8>> = host.iter().map(|b| DeviceBuffer::from_slice(b).unwrap()).collect();
    // the same experts in a pool, expert e in slot 255 - 3 e mod 256 (a permutation)
    let slot_of: Vec<u32> = (0..NE).map(|e| ((255 + 3 * NE - 3 * e) % NE) as u32).collect();
    let blob = 3 * PART;
    let mut pool = DeviceBuffer::<u8>::new(NE * blob).unwrap();
    for (e, &sl) in slot_of.iter().enumerate() {
        let b: Vec<u8> = host.iter().flat_map(|h| h[e * PART..(e + 1) * PART].iter().copied()).collect();
        pool.slice_mut(sl as usize * blob, blob).copy_from(&b).unwrap();
    }
    for t in [1usize, 37, 300] {
        // uneven routing, 8 distinct experts per row, expert 200 and up never used: their table entries are junk
        let ids: Vec<i32> = (0..t)
            .flat_map(|_| {
                let mut row: Vec<i32> = vec![];
                while row.len() < 8 {
                    let e = (rnd() % 200 * (rnd() % 100) / 100) as i32;
                    if !row.contains(&e) {
                        row.push(e);
                    }
                }
                row
            })
            .collect();
        let mut f = |n: usize| DeviceBuffer::from_slice(&(0..n).map(|_| rnd() as f32 / (1u64 << 30) as f32 - 1.0).collect::<Vec<_>>()).unwrap();
        let (x, w) = (f(t * DIM), f(t * 8));
        let di = DeviceBuffer::from_slice(&ids).unwrap();
        let new = |n: usize| DeviceBuffer::<f32>::new(n).unwrap();
        let (mut a0, mut a1, mut y0, mut y1) = (new(8 * t * FF), new(8 * t * FF), new(t * DIM), new(t * DIM));
        for j in 0..t.min(5) {
            let (i, xj, wj) = (di.slice(j * 8, 8), x.slice(j * DIM, DIM), w.slice(j * 8, 8));
            moe_gate_up_q6k_p(&res[0], &res[1], &i, &xj, &mut a0, FF, DIM, 8).unwrap();
            moe_down_q6k_p(&res[2], &i, &wj, &a0, &mut y0, FF, DIM, 8).unwrap();
            let v = SlotView { pool: &pool, blob, slot: ids[j * 8..j * 8 + 8].iter().map(|&e| slot_of[e as usize]).collect() };
            moe_gate_up_slot8(&v, &xj, &mut a1, FF, DIM).unwrap();
            moe_down_slot8(&v, &wj, &a1, &mut y1, FF, DIM).unwrap();
            assert!(bits(&a0, 8 * FF) == bits(&a1, 8 * FF) && bits(&y0, DIM) == bits(&y1, DIM), "decode, row {j} of {t}");
        }
        let (mut offs, mut perm) = (DeviceBuffer::<i32>::new(257).unwrap(), DeviceBuffer::<i32>::new(moe_perm_len(t)).unwrap());
        moe_sort(&di, t, &mut offs, &mut perm).unwrap();
        let (mut p0, mut p1) = (new(8 * t * DIM), new(8 * t * DIM));
        moe_gate_up_g(&res[0], &res[1], &offs, &perm, &x, &mut a0, FF, DIM, t).unwrap();
        moe_down_g(&res[2], &offs, &perm, &w, &a0, &mut p0, &mut y0, FF, DIM, 8, t).unwrap();
        let slot = slot_of.iter().enumerate().map(|(e, &s)| if e < 200 { s } else { 0 }).collect();
        moe_rows_slots(&SlotView { pool: &pool, blob, slot }, &offs, &perm, &x, &w, &mut a1, &mut p1, &mut y1, FF, DIM, t).unwrap();
        assert!(bits(&a0, 8 * t * FF) == bits(&a1, 8 * t * FF), "grouped gate / up, t {t}");
        assert!(bits(&y0, t * DIM) == bits(&y1, t * DIM), "grouped down, t {t}");
        assert!(bits(&y0, t * DIM).iter().any(|&b| b << 1 != 0), "all zero, t {t}");
    }
}
