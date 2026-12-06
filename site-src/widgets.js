// Bespoke Interactive CUDA SGEMM Labs for siboehm/SGEMM_CUDA (CN Guide)
(function () {
  const KERNELS = [
    { id: 0, name: 'cuBLAS FP32', gflops: 23249.6, pct: 100.0, url: '', note: 'NVIDIA 闭源参考基线（RTX A6000, 4096×4096×4096）' },
    { id: 1, name: 'K1: Naive', gflops: 309.0, pct: 1.3, url: 'k1-naive/', note: '每线程计算 1 个输出，行主序非合并访存' },
    { id: 2, name: 'K2: GMEM Coalescing', gflops: 1986.5, pct: 8.5, url: 'k2-coalescing/', note: '交换 x/y 索引令同 Warp 32 线程连续读 B 行（+6.4x）' },
    { id: 3, name: 'K3: SMEM Blocking', gflops: 2980.3, pct: 12.8, url: 'k3-smem-blocking/', note: '32×32 分块缓存到片上 SRAM，受限于共享内存访问延迟' },
    { id: 4, name: 'K4: 1D Blocktiling', gflops: 8474.7, pct: 36.5, url: 'k4-1d-blocktiling/', note: '每线程算 TM=8 个结果，大幅削减 SMEM 访存比例（+2.8x）' },
    { id: 5, name: 'K5: 2D Blocktiling', gflops: 15971.7, pct: 68.7, url: 'k5-2d-blocktiling/', note: '每线程算 TM×TN=8×8=64 个输出，寄存器外积复用（+1.9x）' },
    { id: 6, name: 'K6: float4 Vectorize', gflops: 18237.3, pct: 78.4, url: 'k6-vectorize/', note: '128-bit 向量化加载 LDG.128/LDS.128 + As 转置存储' },
    { id: 7, name: 'K7: Linearize', gflops: 16213.4, pct: 69.7, url: 'k7-bank-conflicts/', note: '线性化重写消除读取冲突，但丧失 LDS.128 并新增写冲突' },
    { id: 8, name: 'K8: Extra-Col', gflops: 16459.2, pct: 70.8, url: 'k8-bank-extra-col/', note: 'extraCols=5 填充破坏 16B 对齐，产生 4-way 写冲突且未消除同行冲突' },
    { id: 9, name: 'K9: Autotuning', gflops: 19721.0, pct: 84.8, url: 'k9-autotuning/', note: '模板参数搜索最佳 BM/BN/BK/TM/TN，压榨寄存器与占用率平衡' },
    { id: 10, name: 'K10: Warptiling', gflops: 21779.3, pct: 93.7, url: 'k10-warptiling/', note: 'Block → Warp → Thread 三级分块 + 局部性最优映射' },
    { id: 11, name: 'K11: Double Buffering', gflops: 17278.3, pct: 74.3, url: 'k11-double-buffering/', note: '半块 Warp 分工双缓冲：三阶段屏障与寄存器膨胀导致性能回落' },
    { id: 12, name: 'K12: cp.async Pipeline', gflops: 0, pct: 0, url: 'k12-double-buffering-async/', note: 'cuda::memcpy_async 异步双缓冲原型，揭示现代 CUTLASS / Tensor Core 演进路径' }
  ];

  const REGISTRY = {
    'sgemm-ladder'(el) {
      let selected = 10;
      function render() {
        const cur = KERNELS.find(k => k.id === selected) || KERNELS[0];
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互天梯 · 12 个 CUDA SGEMM Kernel 性能跃迁（RTX A6000, 4096³ FP32）</div>
            <span class="w-badge">${cur.gflops > 0 ? `${cur.gflops.toLocaleString()} GFLOP/s (${cur.pct}% cuBLAS)` : '异步原型（未入榜基准表）'}</span>
          </div>
          <div style="display:flex;flex-direction:column;gap:0.42rem;margin:0.65rem 0;">
            ${KERNELS.map(k => `
              <button type="button" data-kid="${k.id}" style="display:grid;grid-template-columns:165px 1fr 96px;align-items:center;gap:0.6rem;padding:0.35rem 0.5rem;border-radius:6px;border:1px solid ${k.id===selected?'var(--primary)':'var(--border)'};background:${k.id===selected?'var(--primary-soft)':'var(--bg)'};cursor:pointer;text-align:left;color:var(--text);">
                <span style="font-size:0.78rem;font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${k.name}</span>
                <span style="display:block;height:14px;background:var(--surface-2);border-radius:4px;overflow:hidden;">
                  <span style="display:block;height:100%;width:${Math.min(100, k.pct)}%;background:${k.id===0?'#10b981':'var(--primary)'};border-radius:4px;"></span>
                </span>
                <span style="font-family:var(--font-mono);font-size:0.74rem;text-align:right;color:var(--text-muted);">${k.gflops > 0 ? `${k.pct.toFixed(1)}%` : 'Prototype'}</span>
              </button>
            `).join('')}
          </div>
          <div style="padding:0.65rem 0.85rem;border-radius:8px;background:var(--surface-2);font-size:0.84rem;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
            <span><strong>${cur.name}</strong>：${cur.note}</span>
            ${cur.url ? `<a href="${cur.url}" style="font-weight:700;color:var(--primary);text-decoration:none;">进入该章精读 →</a>` : ''}
          </div>
        `;
        el.querySelectorAll('[data-kid]').forEach(b => b.addEventListener('click', () => { selected = +b.dataset.kid; render(); }));
      }
      render();
    },

    'sgemm-roofline'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互计算器 · RTX A6000 SGEMM Roofline 与理论最短耗时</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>矩阵尺寸 M=N=K</span><span class="w-val" data-vn>4096</span></span><input type="range" min="256" max="8192" step="256" value="4096" data-n /></label>
          <label class="w-field"><span class="w-field-row"><span>GPU FP32 峰值 (TFLOP/s)</span><span class="w-val" data-vf>30.9</span></span><input type="range" min="10" max="80" step="0.5" value="30.9" data-f /></label>
          <label class="w-field"><span class="w-field-row"><span>HBM 显存带宽 (GB/s)</span><span class="w-val" data-vb>768</span></span><input type="range" min="300" max="3350" step="32" value="768" data-b /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const nEl = el.querySelector('[data-n]'), fEl = el.querySelector('[data-f]'), bEl = el.querySelector('[data-b]');
      const vn = el.querySelector('[data-vn]'), vf = el.querySelector('[data-vf]'), vb = el.querySelector('[data-vb]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const N = +nEl.value, peakF = +fEl.value, bw = +bEl.value;
        vn.textContent = N; vf.textContent = `${peakF.toFixed(1)} TFLOP/s`; vb.textContent = `${bw} GB/s`;
        const flops = 2 * N * N * N + N * N;
        const bytes = 3 * N * N * 4; // read A, B, write C (ideal minimum)
        const ai = flops / bytes;
        const ridge = (peakF * 1e3) / bw; // FLOP/Byte
        const tComputeMs = (flops / (peakF * 1e12)) * 1e3;
        const tMemMs = (bytes / (bw * 1e9)) * 1e3;
        const bound = ai >= ridge ? 'Compute-Bound（算力受限）' : 'Memory-Bound（带宽受限）';
        badge.textContent = `拐点 ${ridge.toFixed(1)} FLOP/B · ${bound}`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">总浮点计算量</div><div class="w-kpi-val">${(flops/1e9).toFixed(1)} GFLOP</div></div>
          <div class="w-kpi"><div class="w-kpi-label">理论算术强度</div><div class="w-kpi-val" style="color:var(--primary)">${ai.toFixed(1)} FLOP/B</div></div>
          <div class="w-kpi"><div class="w-kpi-label">纯计算时间下界</div><div class="w-kpi-val">${tComputeMs.toFixed(2)} ms</div></div>
          <div class="w-kpi"><div class="w-kpi-label">纯访存时间下界</div><div class="w-kpi-val">${tMemMs.toFixed(3)} ms</div></div>
        `;
      }
      [nEl, fEl, bEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'sgemm-tiling-ai'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互实验室 · 2D Blocktiling 算术强度与寄存器占用计算器</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>Block Tile BM=BN</span><span class="w-val" data-vbm>128</span></span><input type="range" min="32" max="128" step="32" value="128" data-bm /></label>
          <label class="w-field"><span class="w-field-row"><span>BK (K 维分块)</span><span class="w-val" data-vbk>8</span></span><input type="range" min="8" max="32" step="8" value="8" data-bk /></label>
          <label class="w-field"><span class="w-field-row"><span>Thread Tile TM=TN</span><span class="w-val" data-vtm>8</span></span><input type="range" min="1" max="8" step="1" value="8" data-tm /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const bmEl = el.querySelector('[data-bm]'), bkEl = el.querySelector('[data-bk]'), tmEl = el.querySelector('[data-tm]');
      const vbm = el.querySelector('[data-vbm]'), vbk = el.querySelector('[data-vbk]'), vtm = el.querySelector('[data-vtm]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const BM = +bmEl.value, BK = +bkEl.value, TM = +tmEl.value;
        vbm.textContent = `${BM}×${BM}`; vbk.textContent = BK; vtm.textContent = `${TM}×${TM}`;
        const threads = Math.round((BM * BM) / (TM * TM));
        const smemKB = ((BM * BK * 2) * 4) / 1024;
        const gmemAI = (2 * BM * BM * BK) / ((BM * BK * 2) * 4);
        const smemReadsPerDot = TM + TM; // load TM from As, TM from Bs per k
        const fmasPerDot = TM * TM;
        const smemAI = (2 * fmasPerDot) / (smemReadsPerDot * 4);
        const regsPerThread = TM * TM + 2 * TM + 16;
        badge.textContent = `每 Block ${threads} 线程 · 约 ${regsPerThread} 寄存器/线程`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">GMEM 算术强度</div><div class="w-kpi-val">${gmemAI.toFixed(1)} FLOP/B</div></div>
          <div class="w-kpi"><div class="w-kpi-label">SMEM 算术强度</div><div class="w-kpi-val" style="color:var(--primary)">${smemAI.toFixed(2)} FLOP/B</div></div>
          <div class="w-kpi"><div class="w-kpi-label">每线程 FMA / SMEM Load</div><div class="w-kpi-val">${(fmasPerDot / smemReadsPerDot).toFixed(2)}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">SMEM 占用/Block</div><div class="w-kpi-val">${smemKB.toFixed(1)} KB</div></div>
        `;
      }
      [bmEl, bkEl, tmEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'sgemm-bank-sim'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互模拟器 · Shared Memory 32-Bank 映射与 Extra-Col Padding 冲突检测</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>矩阵列宽 Stride (floats)</span><span class="w-val" data-vs>32</span></span><input type="range" min="16" max="128" step="16" value="32" data-s /></label>
          <label class="w-field"><span class="w-field-row"><span>Extra-Col Padding</span><span class="w-val" data-vp>0</span></span><input type="range" min="0" max="4" step="1" value="0" data-p /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const sEl = el.querySelector('[data-s]'), pEl = el.querySelector('[data-p]');
      const vs = el.querySelector('[data-vs]'), vp = el.querySelector('[data-vp]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const stride = +sEl.value, pad = +pEl.value, eff = stride + pad;
        vs.textContent = stride; vp.textContent = `+${pad}`;
        const counts = new Array(32).fill(0);
        for (let lane = 0; lane < 32; lane++) counts[(lane * eff) % 32]++;
        const maxWay = Math.max(...counts);
        const uniqueBanks = counts.filter(c => c > 0).length;
        badge.textContent = maxWay === 1 ? '无冲突（1-way，零延迟损耗）' : `${maxWay}-way Bank Conflict！`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">有效行跨度</div><div class="w-kpi-val">${eff} floats</div></div>
          <div class="w-kpi"><div class="w-kpi-label">命中独立 Bank 数</div><div class="w-kpi-val">${uniqueBanks} / 32</div></div>
          <div class="w-kpi"><div class="w-kpi-label">最大冲突路数</div><div class="w-kpi-val" style="color:${maxWay===1?'#10b981':'#ef4444'}">${maxWay}-way</div></div>
          <div class="w-kpi"><div class="w-kpi-label">128-bit 向量化对齐</div><div class="w-kpi-val">${eff % 4 === 0 ? '4-float 对齐 ✓' : '破坏 float4 对齐 ✗'}</div></div>
        `;
      }
      [sEl, pEl].forEach(i => i.addEventListener('input', draw));
      draw();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-widget]').forEach(el => {
      el.classList.add('interactive-widget');
      const fn = REGISTRY[el.dataset.widget];
      if (fn) try { fn(el); } catch (e) { console.error(e); }
    });
  });
})();
