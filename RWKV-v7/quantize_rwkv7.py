#!/usr/bin/env python3
# Run these examples from the script directory. Replace model.pth with the original RWKV-7 G1 checkpoint.
# On Linux with an NVIDIA GPU, install a CUDA-enabled build of PyTorch first, then run:
#   python -m pip install triton numpy gguf==0.19.0
#
# The default output is model.Q4_K.gguf. Use --bits for the body and output head, and -o for the output path:
#   python quantize_rwkv7.py model.pth
#   python quantize_rwkv7.py model.pth --bits 5 -o model.Q5_K.gguf
#   python quantize_rwkv7.py model.pth --bits 6 -o model.Q6_K.gguf
#   python quantize_rwkv7.py model.pth --bits 8 -o model.Q8_0.gguf
#
# Recommended general-purpose settings (defaults for all models and bit widths):
#   --preset tools --body-dual --feedback-span full --reverse-feedback --high-first --activation-correction 0.125 --projection-scale
# These settings work well in general, though individual models or bit widths may benefit from tuning.
#
# P3 is on by default. It jointly scales g2 with the attention output projection and ln2 with the FFN key
# projection without adding inference parameters. To disable it:
#   python quantize_rwkv7.py model.pth --bits 4 --no-projection-scale -o unscaled.Q4_K.gguf
# Try --rkv-scale (shared ln1 scaling) and --ffn-scale search (FFN hidden channels) separately or together:
#   python quantize_rwkv7.py model.pth --projection-scale --rkv-scale --ffn-scale search -o extended.Q4_K.gguf
# Select among 16 scaling combinations per layer by residual block output error. Omit fixed scaling flags:
#   python quantize_rwkv7.py model.pth --bits 4 --auto-scale -o auto.Q4_K.gguf
# Add --measure-kl to report full-model calibration KL (nats/token) in the final JSON without changing the weights.

# Use 0.25 correction, or select the 85-text preset with only direct and forward feedback candidates per row:
#   python quantize_rwkv7.py model.pth --bits 5 --activation-correction 0.25 -o quarter.Q5_K.gguf
#   python quantize_rwkv7.py model.pth --preset symbols --no-projection-scale --no-reverse-feedback --no-high-first --no-activation-correction -o previous.Q4_K.gguf
# --no-activation-correction disables quantized prefix replay; --activation-correction 0 keeps replay without correcting weights.
# CUDA Graphs accelerate repeated superblock fitting by default. Use --no-fit-graph if unsupported.
# --no-body-dual also disables reverse feedback, high-first ordering, activation correction and P3 by default.
# Select the 77-text preset with segmented feedback and no per-row selection:
#   python quantize_rwkv7.py model.pth --preset pretrain --no-body-dual --feedback-span 1024 -o legacy.gguf
# --feedback-span full spans the entire row, even for widths like 2560. Large matrices take more time and GPU memory.
# A numeric limit selects the largest power of two that divides the input width and does not exceed the limit.
#
# Q4/Q5/Q6 use Q6_K embeddings; Q8 uses Q8_0. All modes jointly fit emb with ln0 and head with ln_out.
# All bit widths use 89 independent built-in calibration texts by default (tools, 60,420 positions). No external corpus is required.
# Use --preset symbols to omit the four extra tool dialogues. Prefer preset names: token totals change when texts are edited.
# Append a whole UTF-8 file to the preset. Add BOS once, then reset state every 65,536 positions:
#   python quantize_rwkv7.py model.pth --append-calibration rwkv7-calibration-v6.txt -o augmented.gguf
# For 77 texts, use --preset pretrain. Existing output files are never overwritten.
# For 45 texts, use --preset multilingual-v2. For the original 33 plus new prose, use --preset extended-pretrain.
# Previous 41-text preset: python quantize_rwkv7.py model.pth --preset multilingual -o v1.gguf
# Previous 33-text preset: python quantize_rwkv7.py model.pth --preset extended -o old.gguf
# The script looks for rwkv_vocab_v20230424.txt in the working directory, then in the cache, before downloading it.
# Use --vocab to specify a local file. Reduce --tile and --chunk if GPU memory is limited:
#   python quantize_rwkv7.py model.pth --vocab ./rwkv_vocab_v20230424.txt --tile 1024 --chunk 2048 -o small_gpu.gguf

"""Quantize a BlinkDL RWKV-7 G1 .pth to GGUF on one NVIDIA GPU.

pip install torch triton numpy gguf==0.19.0
python quantize_rwkv7.py model.pth -o model.gguf
Default: Q4_K body and output, Q6_K embedding jointly fit with ln0;
All bit widths default to 89 independent texts (tools, 60420 positions),
per-row selection with full-row forward, reverse and high-energy-first
feedback, a 0.125 correction from decoded prefix activations, and P3
projection scaling for attention output and FFN key.
Use --bits 8 for Q8_0 embedding, body and output.
Use --preset base for the original single 8192-position calibration.
For offline use, put rwkv_vocab_v20230424.txt in the working directory or pass --vocab.
Use --calibration a.txt b.txt to replace the built-in multilingual/code samples.
No Albatross checkout, other GGUF, evaluation data or compiled extension needed.
"""

import argparse
import ast
import hashlib
import json
import os
import re
import tempfile
import time
import urllib.request
from functools import lru_cache
from pathlib import Path

import gguf
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

VOCAB_SHA = "e6dee3d4e31b4d5c40ac99508ac6c701ceef4bed681bf2167ce9a908552bca89"
VOCAB_URL = (
    "https://raw.githubusercontent.com/BlinkDL/Albatross/"
    "545dd1870ea6cf424d7f7d4da16b7f87491405db/_ref_slower_/reference/rwkv_vocab_v20230424.txt"
)
ROLES = ("att.receptance", "att.key", "att.value", "att.output", "ffn.key", "ffn.value")
INPUTS = ROLES[:3] + ("ffn.key",)
Q = gguf.GGMLQuantizationType
FORMATS = {
    4: (Q.Q4_K, gguf.LlamaFileType.MOSTLY_Q4_K_M),
    5: (Q.Q5_K, gguf.LlamaFileType.MOSTLY_Q5_K_M),
    6: (Q.Q6_K, gguf.LlamaFileType.MOSTLY_Q6_K),
    8: (Q.Q8_0, gguf.LlamaFileType.MOSTLY_Q8_0),
}

# Original texts: 8191 World tokens as one stream, plus a single initial 0.
CALIBRATION_TEXT = (
    """The last night train pulled in at 11:42. Mina carried a brown envelope with no address, just two words in pencil: East Gate. At the end of the platform the clock was running seven minutes slow. She had been here once before, in winter, when there was a bookshop next to the stairs.
"Did he leave a message?" she asked.
"No," the stationmaster said. "He left a key."
By morning a thin line of light had appeared beneath the door. The key was still warm. In her notebook she drew the shape of the corridor from memory and marked the three places where the brickwork had been repaired.

We estimate the response of a coupled system to a small change in the input. For each of the 24 stations, measurements were recorded at 10-minute intervals over a period of six months. After removing incomplete records, we retained 93.7% of the observations. The residuals exhibit a clear temporal pattern, even after controlling for the mean daily temperature. A comparison of the two panels in Fig. 3 suggests that the apparent improvement is due in part to changes in the sampling distribution. We therefore report results under both an independent split and a chronological split. All error bars indicate one standard deviation across five trials.

天刚亮，城南的旧桥还躲在雾里。李师傅把修好的收音机放在窗台上，慢慢转动旋钮。起初只有沙沙声，过了一会儿，一个清晰的声音在报时。今天是星期三，早上六点整。巷子口卖豆浆的人掀开了锅盖，白汽一直飘到二楼。
“您记得这台机器是什么时候买的吗？”
“记得。那年夏天，我第一次坐船去上海。回来时带了两件东西，一件是给你外婆的蓝布，一件就是它。”
小夏翻到说明书的最后一页，发现背面写着两行数字。它们看起来像电话号码，可是最前面为什么还有一个负号？

问题：两列火车从相距 420 千米的两地同时出发，相向而行。甲车每小时行驶 80 千米，乙车每小时行驶 60 千米，几小时后相遇？
解答：每经过一小时，它们之间的距离就缩短 80 + 60 = 140 千米。因此相遇的时间为 420 ÷ 140 = 3 小时。检验：甲车行驶了 240 千米，乙车行驶了 180 千米，两车的路程之和恰好是 420 千米。
补充说明：若甲车晚出发半小时，应先扣除乙车独自行驶的路程，再计算两车同时行驶的时间。

昨日の夕方、駅前の小さな図書館に寄った。返却期限を過ぎた本を窓口に出すと、係の人は笑って、次の予約は入っていませんよ、と言った。窓の外では雨が降り始めていた。私は傘を忘れたことに気づき、もう少しここで本を読むことにした。
서울의 작은 공원에는 오래된 지도가 걸려 있다. 지금은 넓은 도로가 지나가는 자리에 예전에는 물이 흘렀다고 한다. 우리는 지도를 따라 천천히 걸으며 사라진 다리의 흔적을 찾았다.

Le comité a publié vendredi un premier bilan de la saison. Malgré une hausse des dépenses, les recettes restent proches des prévisions. Les résultats détaillés seront disponibles à la fin du mois.
La carretera que une los dos pueblos se cerró a las ocho de la mañana. Según las autoridades locales, la circulación volverá a la normalidad antes del domingo.
Die Daten werden zunächst im Arbeitsspeicher abgelegt. Sobald die Verbindung wieder verfügbar ist, sendet das Gerät die fehlenden Nachrichten in der richtigen Reihenfolge.

В начале апреля на реке ещё лежал лёд. Мы вышли из дома рано утром и через час добрались до старой станции. В расписании было всего два поезда, и оба отправлялись после полудня.
في صباح اليوم التالي خرجنا من المدينة قبل شروق الشمس، وكان الطريق إلى القرية يمر بين الحقول. توقفنا عند الجسر الصغير لنسأل عن الطريق.
यह पुस्तक पहली बार दस वर्ष पहले प्रकाशित हुई थी। नए संस्करण में कई उदाहरण और अभ्यास जोड़े गए हैं।

Let $X_1,\\ldots,X_n$ be independent random variables with mean $\\mu$ and finite variance $\\sigma^2$. Define $S_n=\\sum_{i=1}^n X_i$. By independence,
\\[
  \\mathbb{E}[(S_n-n\\mu)^2] = \\sum_{i=1}^n \\operatorname{Var}(X_i) = n\\sigma^2.
\\]
Consequently, for any $\\epsilon>0$, Chebyshev's inequality gives
$\\Pr(|S_n/n-\\mu|\\ge\\epsilon)\\le \\sigma^2/(n\\epsilon^2)$.
The right-hand side converges to zero as $n\\to\\infty$, which proves the claim. Note that this argument does not require the variables to have identical distributions.

from collections import defaultdict
from pathlib import Path
import json
def read_events(folder: Path, limit: int = 1000):
    counts = defaultdict(int)
    for path in sorted(folder.glob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                event = json.loads(line)
                user = event.get("user_id")
                if user is None:
                    continue
                counts[user] += 1
                if len(counts) >= limit:
                    return dict(counts)
    return dict(counts)
if __name__ == "__main__":
    print(read_events(Path("data")))

#include <algorithm>
#include <cstdint>
#include <vector>
namespace indexer {
struct Range {
    std::uint64_t begin, end;
    bool empty() const { return begin >= end; }
};
std::vector<Range> merge(std::vector<Range> input) {
    std::sort(input.begin(), input.end(), [](const Range& a, const Range& b) {
        return a.begin < b.begin;
    });
    std::vector<Range> out;
    for (const auto& r : input) {
        if (r.empty()) continue;
        if (out.empty() || r.begin > out.back().end) {
            out.push_back(r);
        } else {
            out.back().end = std::max(out.back().end, r.end);
        }
    }
    return out;
}
} // namespace indexer

export async function loadRows(url, signal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error("HTTP " + response.status);
  const { items = [], next = null } = await response.json();
  return {
    rows: items.map(({ id, title, tags }) => ({
      id, title: title.trim(), tags: tags ?? []
    })),
    next
  };
}
SELECT account_id, COUNT(*) AS n, SUM(amount) AS total
FROM payments WHERE status = 'paid' AND created_at >= '2025-01-01'
GROUP BY account_id HAVING COUNT(*) > 2 ORDER BY total DESC LIMIT 20;

# Storage format
Each page starts with a 32-byte header followed by a variable-length payload.
| Offset | Type | Description |
| ------ | ---- | ----------- |
| 0x00   | u32  | Magic number |
| 0x04   | u16  | Version |
| 0x06   | u16  | Flags |
Example configuration:
{"version":2,"name":"archive","enabled":true,"ports":[8080,8081],"limits":{"size":4096,"timeout":0.25}}
2025-06-02 09:41:35.037 INFO worker=3 read=8192 written=7168
2025-06-02 09:41:35.109 WARN worker=3 retry=1 delay_ms=500
"""
    + r"""
第七章　潮水
十月的最后一个星期天，县里的测绘队带着一箱玻璃底片上了岛。渡船靠岸时，海面平静，船头的缆绳却绷得笔直。水底有一道向北的急流，老周说，从前的船工都知道怎样借这道水过浅滩。我们顺着石阶往上走，在第三个平台看见一块铜牌，上面刻着“零点”。一个孩子蹲在旁边，用粉笔给石缝里的小螃蟹画了一座城。
午饭后，我们把底片放在白纸上，逐张对着窗户看。码头、盐田、小学的操场都认得出来，偏偏少了灯塔。队长抽出一张折了角的照片，指给我看远处一条细细的白线。我说那是浪，他没争辩，只让我沿着白线一直往右看。尽头有个黑点，放大了才发现，竟是两个人抬着一架梯子。原来，那年春天塔还没盖好，照片上留下的是岸边新刷的围墙。
傍晚，潮水漫过最下面的两级台阶。我们又去找那块铜牌。粉笔画已经模糊了，城门外多了一条小船，船上站着三个戴草帽的人。老周看了半天，忽然笑起来：“这孩子把咱们也画进去了。”

User: 能不能用厨房里的东西说明什么叫热容量？别用公式。
Assistant: 拿两只大小相同的杯子，一只装满水，另一只只装半杯。假如它们起初一样凉，想把水加热到同一温度，满杯就得多吸收一些热量。这里比较的是两杯水各自的热容量。
User: 那比热容呢？
Assistant: 这次固定质量，把水换成等重的食用油。要让它们都升高一度，水需要吸收更多热量。把比较的对象限定为单位质量，说的就是比热容。

【讀者來信】編輯您好，我在上期的路線圖上看到一條穿越山谷的虛線。請問這是尚未完工的步道，還是以前留下的產業道路？若帶小朋友同行，從哪個入口走比較合適？
編輯回覆：謝謝您提醒。圖例漏印了一項，虛線代表季節性開放的步道。北側入口有公車站和洗手間，沿途坡度較緩；南段有兩處陡坡，雨後容易打滑。出發前請向遊客中心確認開放情況。

Field notes, day 19 — one week after the move
By the time we unloaded the last crate, the shadow of the ridge had reached the orchard. The new shed had everything we had asked for except a level floor. A marble dropped at the door rolled all the way to the far corner and disappeared under a cabinet. This would not ordinarily have mattered, but the cabinet contained the balance we planned to use for every measurement that summer.
We could have raised the low end with a wedge. Instead, Jo suggested turning the instrument through half a circle and weighing the same sample again. If the error changed sign, we could cancel it by averaging the readings. If it did not, no amount of careful averaging would save the experiment. We tried it on a brass cylinder from the box marked STANDARDS, then on a handful of dry beans wrapped in paper. The cylinder weighed exactly the same both ways. The beans did not.
It took another hour to notice the draft. When the window above the desk was open, a thin strip of paper on the pan lifted at one edge. The difference was barely visible to the eye but easy to see in the last two digits of the display. We shut the window, reset the zero point, and began again. Somewhere under the cabinet the marble was still waiting.

Subject: Re: revised schedule for the northbound service
From: Mara Lee <mara@example.org>
To: Planning Group <planning@example.org>
Hi all,
> Will the 08:15 bus still meet the ferry on weekdays?
Yes, except on the first Monday in May, when the pier will be closed for inspection. I've attached a draft with the exceptions highlighted. Please check the footnotes on pp. 6–8 before we send this to print. In particular, “arrival” means the time the doors open, not the time the bus enters the terminal.
Thanks,
Mara

Abstract. A sparse sensor network can distinguish a moving source from a stationary source only if its clocks are sufficiently well synchronized. We study the case in which each clock has an unknown offset and a slowly varying drift. Rather than fitting an unrestricted trajectory, we model the path as a sequence of straight segments whose endpoints coincide with observed changes in direction. This choice reduces the number of free parameters but introduces a bias near sharp turns.
3.2 Sensitivity to missing observations
We reran the estimator after independently dropping each observation with probability p. At p = 0.2, the median localization error increased from 1.8 to 2.3 m (Table 2). Removing a contiguous interval of the same expected length had a larger effect, especially when the gap overlapped a turn. Results for the latter condition should be interpreted with caution: four of the twelve runs failed to converge within the allotted time and are omitted from the plot. The shaded regions represent the interquartile range, not confidence intervals.

\section{A discrete approximation}\label{sec:approx}
For a fixed step size $h>0$ and an initial value $y_0$, consider
\begin{align}
 y_{k+1} &= y_k + h f(t_k,y_k), & t_k &= kh, \\
 e_{k+1} &= e_k + h \bigl[f(t_k,y(t_k))-f(t_k,y_k)\bigr] + r_k .
\end{align}
Here $e_k=y(t_k)-y_k$. Suppose $|r_k|\le Mh^2/2$ and $f$ is Lipschitz in its second argument with constant $L>0$. Iteration of the inequality
$|e_{k+1}|\le(1+hL)|e_k|+Mh^2/2$ yields, for $kh\le T$ and $e_0=0$,
\[
  |e_k|\le \frac{Mh}{2L}\left((1+hL)^k-1\right)
         \le \frac{Mh}{2L}\left(\mathrm{e}^{LT}-1\right).
\]
The bound is uniform on the finite interval but deteriorates rapidly as $T$ increases.

例 4. 在 1 到 100 中等概率地抽取一个整数，已知它是偶数，求它能被 3 整除的概率。
解：满足已知条件的数一共有 50 个。既是偶数又能被 3 整除，就是 6 的倍数，依次为 6, 12, …, 96，共 16 个。因此所求条件概率为 16/50 = 8/25，而不是 1/3。
追问：把上界改成 102 呢？此时分母为 51，分子为 17，恰好等于三分之一。

User: I paid $84 after a 30% discount. How much was taken off?
Assistant: You paid 70% of the original price. Divide 84 by 0.70 to get $120, then subtract $84. The discount was $36.
User: What if the store had applied two successive 15% discounts instead?
Assistant: The second discount applies to the reduced price: $120 × 0.85 × 0.85 = $86.70. You would have paid $2.70 more.

//! A length-prefixed record reader. Trailing bytes belong to the next record.
use std::io::{self, Read};
const MAX_SIZE: usize = 1 << 20;
pub fn read_record<R: Read>(input: &mut R) -> io::Result<Vec<u8>> {
    let mut header = [0u8; 4];
    input.read_exact(&mut header)?;
    let n = u32::from_le_bytes(header) as usize;
    if n > MAX_SIZE {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "record too large"));
    }
    let mut data = vec![0; n];
    input.read_exact(&mut data)?;
    Ok(data)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_one() {
        let mut src = &b"\x03\0\0\0abc!"[..];
        assert_eq!(read_record(&mut src).unwrap(), b"abc");
        assert_eq!(src, b"!");
    }
}

package stream
import (
    "context"
    "time"
)
// Collect returns early if the producer closes the input channel.
func Collect(ctx context.Context, in <-chan int, delay time.Duration) ([]int, error) {
    timer := time.NewTimer(delay)
    defer timer.Stop()
    var buf []int
    for {
        select {
        case <-ctx.Done():
            return buf, ctx.Err()
        case v, ok := <-in:
            if !ok {
                return buf, nil
            }
            buf = append(buf, v)
        case <-timer.C:
            return buf, nil
        }
    }
}

#include <cuda_runtime.h>
template<int BLOCK>
__global__ void row_sum(const float* __restrict__ x,
                        float* __restrict__ out, int cols) {
    __shared__ float partial[BLOCK];
    const int tid = threadIdx.x;
    const float* row = x + blockIdx.x * cols;
    float acc = 0.0f;
    for (int i = tid; i < cols; i += BLOCK)
        acc += row[i];
    partial[tid] = acc;
    __syncthreads();
    for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride)
            partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = partial[0];
}
// Launch one block per row with a power-of-two block size.
void reduce_rows(const float* x, float* y, int rows, int n, cudaStream_t s) {
    if (rows > 0) row_sum<256><<<rows, 256, 0, s>>>(x, y, n);
}

# 可变长度序列按长度降序排列，返回逆置换以恢复原顺序。
import torch
from torch.nn.utils.rnn import pad_sequence
def collate(batch: list[torch.Tensor], pad_id: int = 0):
    lens = torch.tensor([t.size(0) for t in batch])
    lengths, order = lens.sort(descending=True)
    padded = pad_sequence([batch[i] for i in order.tolist()],
                          batch_first=True, padding_value=pad_id)
    mask = torch.arange(padded.size(1))[None, :] < lengths[:, None]
    return padded, mask, order.argsort()
def test_collate():
    data = [torch.tensor([7]), torch.tensor([5, 0, 9])]
    x, mask, inv = collate(data)
    assert x[inv].tolist() == [[7, 0, 0], [5, 0, 9]]
    assert mask.sum(dim=1).tolist() == [3, 1]

diff --git a/lib/paths.py b/lib/paths.py
index 4d82b3f..71a02ed 100644
--- a/lib/paths.py
+++ b/lib/paths.py
@@ -18,4 +18,6 @@ def parse_path(value):
-    name, ext = value.split(".")
+    name, sep, ext = value.rpartition(".")
+    if not sep or not name:
+        return value, ""
     if not ext:
         raise ValueError("empty extension")
     return name, ext.lower()
$ python -m pytest -q tests/test_paths.py
....F..                                                         [100%]
E   AssertionError: assert ('a', 'gz') == ('a.tar', 'gz')
1 failed, 6 passed in 0.08s
Review: the test ran against an older wheel. After reinstalling the local package in editable mode, all seven cases passed.

<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Reading list</title>
<style>
  main { display: grid; gap: 1rem; grid-template-columns: 2fr 1fr; }
  li[data-read="yes"] a { color: #536471; text-decoration: line-through; }
  @media (max-width: 640px) { main { grid-template-columns: 1fr; } }
</style></head>
<body><main>
  <ol id="books"><li data-read="yes"><a href="/book/42">Wind &amp; Water</a></li></ol>
  <aside aria-label="Filters"><label><input type="checkbox" id="hide"> Hide read books</label></aside>
</main>
<script>
document.querySelector("#hide").addEventListener("change", event => {
  for (const item of document.querySelectorAll("li[data-read=yes]")) {
    item.hidden = event.target.checked;
  }
});
</script></body></html>

WITH daily AS (
    SELECT site, CAST(ts AS DATE) AS day, AVG(value) AS mean_value
    FROM readings
    WHERE quality = 'ok' AND value IS NOT NULL
    GROUP BY site, CAST(ts AS DATE)
)
SELECT site, day, ROUND(mean_value, 3) AS avg_today,
       LAG(mean_value) OVER (PARTITION BY site ORDER BY day) AS prev
FROM daily ORDER BY site, day;
site,day,avg_today,prev
A-07,2026-01-29,-0.032,
A-07,2026-01-30,0.105,-0.032
A-07,2026-01-31,0.094,0.105
B-11,2026-02-01,12.580,
B-11,2026-02-03,13.002,12.580

#!/usr/bin/env bash
set -euo pipefail
for file in "$@"; do
    [[ -f "$file" ]] || continue
    awk -F ',' 'NR>1 && $3!="" {n++; s+=$3} END {if(n) printf "%.4f\n", s/n}' "$file"
done
# build.yaml
name: checks
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
      - run: cmake --build build -j 4
      - run: ctest --test-dir build --output-on-failure

GET /v2/search?q=ice%20cream&lang=fr&page=2 HTTP/1.1
Host: catalog.example.org
Accept: application/json
If-None-Match: "bc3d719e"
HTTP/1.1 200 OK
Content-Type: application/json; charset=utf-8
Cache-Control: max-age=60
{
  "request_id": "aa918d24-7e54-447e-a032-d4b04d35e620",
  "results": [
    {"id": 101, "title": "Glace à la vanille", "price": 3.95, "tags": ["été", "froid"]},
    {"id": 116, "title": "Sorbet citron", "price": 4.20, "note": "Servi dans un verre de 12\""}
  ],
  "next": null,
  "cached": false
}

金曜日の午後、商店街の会議室で夏祭りの打ち合わせがありました。去年は会場の入り口に屋台が集中し、ベビーカーを押して通るのが難しかったそうです。今年は通りの両側に少しずつ間隔を空けて並べることにしました。
「雨が降ったら、演奏会はどうしますか」
「小学校の体育館を借りる予定です。朝七時までに決めて、町内放送でお知らせします」
帰り道、角のパン屋さんが焼きたてのあんパンを一つくれました。袋にはもう、花火の絵が印刷されていました。

전시 안내 | 사진으로 보는 도시의 변화
같은 장소에서 찍은 두 장의 사진을 나란히 놓았습니다. 왼쪽은 1978년 봄, 오른쪽은 지난달의 모습입니다. 건물의 높이와 간판은 달라졌지만 길이 휘어지는 모양은 그대로입니다. 사진 아래에 있는 버튼을 누르면 이 동네에서 어린 시절을 보낸 주민들의 이야기를 들을 수 있습니다.

Почему одни и те же слова в разных словарях стоят в разном порядке? Дело в том, что составители выбирают разные принципы расположения материала. В орфографическом словаре удобно искать слово по первым буквам. В тематическом словаре рядом окажутся названия предметов, связанных с одной областью жизни. Например, к слову «кухня» можно подобрать «чайник», «плита» и «посуда». Выбор зависит от того, какую задачу решает читатель.

La primera vez que hice pan seguí la receta al pie de la letra: 500 g de harina, 325 ml de agua, diez gramos de sal y un poco de levadura. Al cabo de dos horas la masa apenas había crecido. Mi abuela miró el termómetro de la cocina y me preguntó si yo también tendría ganas de levantarme con tanto frío. Desde entonces dejo el cuenco junto a la ventana por la que entra el sol.
—¿Y cómo sabes que ya está listo?
—Presiona la superficie con un dedo. Si la marca desaparece despacio, es hora de encender el horno.

Au troisième étage, la salle de lecture donne sur les toits. On y trouve une collection de cartes anciennes dont certaines portent, dans la marge, des annotations à l'encre rouge. « Ce sont les corrections des marins », explique la conservatrice. Pour les rendre visibles sans abîmer le papier, son équipe a photographié chaque feuille sous plusieurs angles. Les images seront mises en ligne au printemps prochain.
Wer mit dem Fahrrad anreist, kann es kostenlos im Innenhof abstellen. Der Zugang erfolgt über die schmale Gasse hinter dem Museum. Bitte beachten Sie, dass die Eingangstür nach 18 Uhr nur von innen geöffnet werden kann.
Para acompanhar o pedido, informe o número que aparece no comprovante de pagamento. O prazo é contado em dias úteis a partir da confirmação. Caso o endereço esteja incorreto, entre em contato com a loja antes do envio.

في المساء جلست ليلى قرب النافذة تقرأ الرسالة للمرة الثانية. كانت جدتها تصف بيتًا صغيرًا له باب أزرق وشجرة ليمون في وسط الفناء. لم تجد ليلى اسم الشارع في الخريطة الجديدة، لكن سائق الحافلة تذكر المخبز القديم وأشار إلى الطريق المؤدي إلى البحر.
س: متى تفتح المكتبة أبوابها يوم السبت؟
ج: من الساعة التاسعة صباحًا حتى الثانية بعد الظهر، ولا حاجة إلى حجز مسبق.

आज स्कूल में बच्चों ने बारिश का पानी मापने के लिए एक प्रयोग किया। उन्होंने एक खाली बोतल को काटकर उसमें पैमाना लगाया और उसे खुली जगह पर रख दिया। अगले दिन सुबह सबने अपनी कॉपी में पानी की ऊँचाई लिखी। महीने के अंत में वे इन आँकड़ों की मदद से एक ग्राफ बनाएँगे।

เช้าวันนี้ตลาดริมแม่น้ำคึกคักกว่าทุกวัน แม่ค้ากำลังจัดผลไม้ใส่ตะกร้า ส่วนเด็ก ๆ ช่วยกันเขียนป้ายราคา เราซื้อมะม่วงสองกิโลแล้วเดินกลับบ้าน
Khi trời bắt đầu mưa, chúng tôi ghé vào một quán nhỏ bên đường. Chủ quán mang ra hai tách trà nóng và chỉ cho chúng tôi xem những bức ảnh cũ của thành phố.
Bu sabah vapur iskelesinde uzun bir kuyruk vardı. Görevli, sis yüzünden ilk iki seferin iptal edildiğini, bir sonraki vapurun saat onda kalkacağını söyledi.

区间观测记录（续）
站点	时刻	水位/cm	备注
东港	05:40	−12.5	低潮，露出礁石
东港	08:10	+36.0	有小浪
东港	11:25	+98.5	接近高潮
注：水位以石阶旁的铜牌为基准。负值表示海面低于基准面，并非仪器故障。抄录时保留一位小数，缺测项用“—”表示，不要填零。
小夏把记录放到那本旧说明书旁边。原来背面写的不是电话号码，而是外公第一次出海时记下的两组潮位。她找来一支铅笔，在数字旁边轻轻补上了单位。

Appendix B. Reconstructing the timetable
The station clock showed 11:35 when the last train arrived. Mina checked the printed ticket: the scheduled arrival was 11:42, exactly seven minutes later. The watch in the lost-property drawer agreed with the ticket. For the first time that night she wondered whether the clock had been set back on purpose.
She walked down the corridor, counting the patches of new brickwork. At the third patch she held the envelope up to the light. Under the words East Gate, almost hidden by the crease, was the faint impression of a number. She shaded it with the side of her pencil. It was not a date or a platform number. It was the number stamped on the little brass key.
“Where did you say he went?”
The stationmaster folded his newspaper. “I didn't. But if you're going after him, you'd better take the stairs. The lift hasn't worked since January.”

User: Summarize the discrepancy in one sentence, then give the two times in 24-hour format.
Assistant: The platform clock was seven minutes slow when the train arrived.
{"displayed":"23:35","actual":"23:42","offset_minutes":-7}

校对记录：有人把“慢七分钟”理解成火车晚点七分钟。两者不是一回事。已知站台上的钟偏慢，读数加七分钟才是实际到站时间。若要判断列车有没有晚点，还得比较实际到站时间和时刻表上的时间。这一趟恰好正点。

The next morning the stationmaster opened the case with a small brass key, moved the minute hand forward seven marks and closed the glass door. For the rest of the day, passengers arriving early for their trains were surprised to find the station clock telling the right time.
"""
)


# Lengths record the actual World token count including BOS, not a target size.
ARTICLES = (
    (r"""On the last Thursday in March a woman came into my father's shop with a violin case under one arm and a paper bag full of spoons under the other. She put the spoons on the counter first. They made a sound like a small crowd applauding at the end of a long speech.

"Do you buy silver?"

My father took off his glasses and held one of the spoons up to the window. I could see a dent in the bowl and, just above his thumb, the outline of a ship.

"Only if you can tell me where it came from."

"From a drawer," she said, quite seriously. "The second one down."

I was fourteen that spring, old enough to know when to make myself scarce. I went through to the back room and turned on the radio. The man who read the shipping forecast was halfway through a list of places where it would rain tomorrow. By the time he reached the islands I could hear someone playing a scale.

I had never heard my father play. There was a photograph of him in the hall, standing with a group of boys in dark jackets on the steps of the town hall, each holding an instrument. I had always assumed he'd borrowed his for the occasion.

The scale stopped. Then came the first four notes of a tune I knew, followed by a pause, a soft curse and the same four notes again. I pushed the door open with my foot.

"Ah," said the woman. "You have an audience."

My father looked at me over the top of his glasses. He had put them back on upside down. He handed me the bow.

"Your turn."

Years later, when we were clearing out the shop, my sister asked me what had become of the violin. I told her the truth: the woman had taken it home on the bus, along with every spoon except the one with the ship on it.

"And where's that one?"

I knew exactly where it was. Every morning for as long as I could remember, my father had used it to measure the tea. I pulled out the second drawer and there it lay, the little ship sailing steadily towards the handle.

My sister held it to the light. "That's odd," she said. "Look at the sail."

The dent I remembered was still there. What I had taken for a patch of tarnish was a small engraved date, and the date was my birthday.""", 512),
    (r"""港口旧址考察记

旧海关大楼是一座三层砖木建筑，正门朝西，门楣上刻着一八九六年的字样。若从今天的街道看过去，很难理解当初为什么要把最漂亮的一面留给一堵仓库的后墙。直到我们在档案馆找到那张手绘的航道图，才发现脚下这条街在一百年前还是河床。

“你把图倒过来试试。”馆员递给我一把放大镜，“那时候画船图的人习惯把上游放在上面。”

图纸右下角密密麻麻写着十几行小字，其中有一句提到，因新码头尚未竣工，旅客须在浮桥换乘小艇。同行的建筑师用铅笔在透明纸上描出浮桥的轮廓，又把它叠到一张现代测绘图上。桥的另一头恰好落在市立剧院的售票处。

档案袋里还有一张折成四折的西班牙文说明页。建筑师指着第二段最后一行，让我记下那几个蓝色的数字：

«La antigua aduana, construida a finales del siglo XIX, conserva una escalera de madera que comunica las oficinas con la galería del primer piso. En la pared norte todavía pueden verse las marcas de dos inundaciones. La más alta, fechada en noviembre de 1911, se encuentra a casi dos metros del suelo.

El edificio dejó de funcionar como aduana en 1936 y durante varias décadas sirvió de almacén. Las obras de restauración comenzaron en 1987. Al retirar el revestimiento de la fachada, los trabajadores descubrieron una serie de números pintados en azul sobre los ladrillos. Según los planos de la época, indicaban el nivel del agua en centímetros.»

我们绕到北墙，粉刷层剥落的地方露出了半个“8”。往下数五皮砖，又有一个“5”。两处相距三十厘米。建筑师把卷尺贴在墙上，我退到街对面拍照。照片放大以后才看清，两个数字右边都还剩下一小截蓝弧，原来是被灰浆盖住的零。

回程的电车在剧院门口停了一站。我坐在靠窗的位置，隔着一排梧桐，正好能平视海关大楼门前那几级通往水面的石阶。""", 654),
    (r"""# 最小二乘迭代的收敛速度

设 $A\in\mathbb{R}^{m\times n}$ 列满秩，$b\in\mathbb{R}^m$。考虑无约束问题
\[
 \min_x F(x)=\tfrac12\|Ax-b\|_2^2.
\]
记 $H=A^\top A$ 的最小、最大特征值分别为 $\mu,L$。

**命题**　若 $0<\eta<2/L$，则从任意初值出发，迭代
$$x_{k+1}=x_k-\eta A^\top(Ax_k-b)$$
均收敛到唯一极小点 $x_*$。

**证明**　由正规方程 $A^\top(Ax_*-b)=0$，误差 $e_k=x_k-x_*$ 满足 $e_{k+1}=(I-\eta H)e_k$。矩阵 $H$ 实对称，可取一组标准正交特征向量作为基。沿特征值 $\lambda$ 对应的方向，每一步将误差分量乘以 $1-\eta\lambda$，故
\[
 \|e_k\|_2\le\max\{|1-\eta\mu|,|1-\eta L|\}^k\|e_0\|_2.
\]
两端的绝对值均小于一，命题得证。

当初始误差沿收缩最慢的特征方向时，上界取等号。令两个端点的收缩因子绝对值相等，得到最优固定步长 $\eta=2/(L+\mu)$。若 $\mu=1,L=9$，则步长为 0.2，两个方向的误差分别乘以 0.8 和 −0.8。前者保持符号，后者逐步交替；两者的渐近收敛因子均为 $(L-\mu)/(L+\mu)$。注意，范数收敛并不要求误差逐分量单调。""", 512),
    (r"""Variación estacional del ruido subacuático en un lago somero

Resumen. Durante dos inviernos consecutivos registramos el sonido en seis puntos situados a distintas profundidades. Tras ajustar por la velocidad del viento y la hora, el nivel medio en la banda de 80 a 250 Hz disminuyó 6,4 dB al formarse la capa de hielo. Los impulsos de alta frecuencia fueron más frecuentes en las dos horas posteriores a la puesta del sol. Su aparición guardó mayor relación con la rapidez del enfriamiento que con la temperatura mínima diaria.

Métodos. Los equipos grabaron a 48 kHz con una resolución de 24 bits. Se corrigió la deriva de cada reloj por interpolación lineal entre dos pulsos de sincronización. En el segundo invierno se excluyeron las estaciones S2 y S5 por filtraciones de agua. Dividimos la señal en intervalos disjuntos de 30 s y estimamos la densidad espectral de potencia mediante ventanas de Hann de 4096 muestras con un solapamiento del 50 %.

Integramos la densidad espectral entre 80 y 250 Hz antes de convertir cada estimación a decibelios (referencia: 1 µPa²). El modelo mixto incluyó un intercepto aleatorio por estación y efectos fijos del viento, la hora, el invierno y la presencia de hielo. En cada una de las 2000 réplicas de remuestreo se seleccionaron días completos dentro de cada invierno. Para un día dado se conservaron juntos los registros de todas las estaciones: una misma racha de viento podía afectar a varios hidrófonos.

Resultados. En la estación menos profunda, un pico próximo a 120 Hz desapareció al apagar una bomba del puerto. La exclusión de esa banda redujo la diferencia estimada en 0,3 dB sin alterar su signo.

Discusión. Un aumento del alcance de propagación al anochecer podría explicar el máximo observado sin que aumentara el número de fracturas. Una red de receptores sincronizados permitiría localizar cada evento a partir de las diferencias entre los tiempos de llegada.

Figura 3a. Espectrogramas de S1 en las 24 h anteriores y posteriores al cierre de la cubierta de hielo. La línea horizontal de 120 Hz se interrumpe durante la parada de la bomba. Los huecos blancos corresponden a pérdidas de señal y se excluyeron del cálculo; no representan periodos de silencio.""", 621),
    (r"""Cross-border rail pass goes on sale Monday
Transport desk | Friday, 16:30

Residents on both sides of the border will be able to use the same ticket on local trains from Monday, following a two-year trial that attracted nearly 40,000 passengers.

The new pass, which costs €29 a month for adults and €14.50 for students, covers services at 37 stations. It cannot be used on international express trains. Passengers who already hold an annual ticket can apply for a partial refund online or at a staffed station.

"It's the first time I've been able to get all the way to work without queuing at the ticket office twice," said Léa Martin, a pastry chef who travels across the river six days a week. "But the last train back still leaves before the end of my shift on Saturdays."

The regional transport authority said it was in talks with both operators about extending the timetable. A decision is expected in September.

Encadré pratique • Où acheter son titre de transport ?

À partir de lundi, les distributeurs automatiques proposeront le nouvel abonnement dans les deux langues. Pour les voyageurs qui ne disposent pas d'un téléphone compatible, une carte rechargeable sera disponible aux guichets. La première carte est gratuite. En cas de perte, son remplacement sera facturé cinq euros.

Les associations d'usagers demandent également un renforcement du service le dimanche et une meilleure coordination avec les autocars interurbains. Selon la présidente du comité local, certaines correspondances ne laissent que trois minutes pour changer de quai.

現地の日本語情報誌から｜通勤者の声
「朝の通勤が楽になるのはありがたいですが、駅までのバスが少ないので、結局車を使うことになりそうです」と、郊外に住む会社員は話している。鉄道会社によると、来月から主要な駅で自転車を預けることができるようになるという。

編集部にも「国境の駅で一度改札を出る必要がありますか」という問い合わせが寄せられた。両社の窓口に確認したところ、普通列車ならそのまま乗り通せる。ただし、同じホームから発車する国際特急には新しい定期券は使えない。券売機では列車名の横にある「R」の表示が目印だ。""", 562),
    (r"""#include <cassert>
#include <cstddef>
#include <limits>
#include <optional>
#include <string_view>

namespace wire {
// 长度字段以十进制 ASCII 编码，冒号后面紧跟原始数据。
// 返回的视图引用输入缓冲区，调用方需要保证其生命周期。
struct Frame {
    std::string_view payload;
    std::size_t consumed;
};

std::optional<Frame> parse_frame(std::string_view input) noexcept {
    using size_type = std::size_t;
    constexpr auto limit = std::numeric_limits<size_type>::max();
    size_type size = 0;
    size_type pos = 0;

    while (pos < input.size() && input[pos] != ':') {
        const char ch = input[pos++];
        if (ch < '0' || ch > '9') {
            return std::nullopt;
        }
        const auto digit = static_cast<size_type>(ch - '0');
        // 先检查再乘，避免无符号整数回绕。
        if (size > (limit - digit) / 10) return std::nullopt;
        size = size * 10 + digit;
    }
    if (pos == 0 || pos == input.size()) return std::nullopt;
    ++pos;
    if (size > input.size() - pos) return std::nullopt;
    return Frame{input.substr(pos, size), pos + size};
}
}  // namespace wire

int main() {
    using namespace std::literals;
    constexpr auto input = "3:a\0b0:"sv;
    auto first = wire::parse_frame(input);
    assert(first && first->payload == "a\0b"sv);
    auto second = wire::parse_frame(input.substr(first->consumed));
    assert(second && second->payload.empty());
    assert(!wire::parse_frame("4:abc"));
    assert(!wire::parse_frame("-1:x"));
    assert(!wire::parse_frame("12"));
    assert(!wire::parse_frame(":bad"));
    // The decimal header itself can overflow even with an empty payload.
    assert(!wire::parse_frame("9999999999999999999999999999999999999999:"));
    assert(wire::parse_frame("3:a:b0:"sv)->consumed == 5);
    return 0;
}""", 577),
    (r"""// router.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';

// 같은 키가 여러 번 나타나면 마지막 값만 남기지 않고 순서를 보존한다.
export function readQuery(input) {
  const params = new URL(input, 'https://example.org/').searchParams;
  const fields = new Map();
  for (const [name, value] of params) {
    const list = fields.get(name) ?? [];
    list.push(value);
    fields.set(name, list);
  }
  return fields;
}

export function pageNumber(fields, fallback = 1) {
  const [raw] = fields.get('page') ?? [];
  if (!raw || !/^[1-9]\d*$/.test(raw)) return fallback;
  const n = Number(raw);
  return Number.isSafeInteger(n) ? n : fallback;
}

test('repeated keys, UTF-8 and fragments', () => {
  const fields = readQuery('/search?tag=c%2B%2B&tag=서울&q=a+b#results');
  assert.deepEqual(fields.get('tag'), ['c++', '서울']);
  assert.equal(fields.get('q')[0], 'a b');
  assert.equal(pageNumber(fields), 1);
});

test('names inherited from Object.prototype are ordinary keys', () => {
  const data = readQuery('?constructor=x&toString=ok&__proto__=');
  assert.equal(data.size, 3);
  assert.deepEqual(data.get('__proto__'), ['']);
});

test('pagination accepts positive decimal integers only', () => {
  for (const raw of ['0', '-2', '1.5', '1e3', '', '999999999999999999']) {
    const args = readQuery('?page=' + encodeURIComponent(raw));
    assert.equal(pageNumber(args, 7), 7);
  }
  assert.equal(pageNumber(readQuery('?page=42&page=2')), 42);
});

test('distinguish an absent key from a blank field', () => {
  const fields = readQuery('/?draft&tag=&tag=a%2Bb');
  assert.equal(fields.has('missing'), false);
  assert.deepEqual(fields.get('draft'), ['']);
  assert.deepEqual(fields.get('tag'), ['', 'a+b']);
});""", 573),
    (r"""## Streaming summaries with bounded memory

Use `RunningStats` to combine measurements from independent files. Each worker keeps only a count, a mean and a sum of squared deviations (M2). Merge partial results before computing the variance. Averaging the per-file variances loses the variation between files.

```python
from dataclasses import dataclass
from math import isclose

@dataclass
class RunningStats:
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def add(self, x: float) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    def merge(self, rhs: "RunningStats") -> None:
        if rhs.n == 0:
            return
        if self.n == 0:
            self.n, self.mean, self.m2 = rhs.n, rhs.mean, rhs.m2
            return
        # 二つのグループの平均値の差を補正する。
        total = self.n + rhs.n
        diff = rhs.mean - self.mean
        self.m2 += rhs.m2 + diff**2 * self.n * rhs.n / total
        self.mean += diff * rhs.n / total
        self.n = total

    @property
    def variance(self) -> float:
        if self.n < 2:
            raise ValueError("need at least two observations")
        return self.m2 / (self.n - 1)

a, b = RunningStats(), RunningStats()
for value in [1, 2, 3]:
    a.add(value)
b.add(10)
a.merge(b)
assert a.n == 4 and isclose(a.mean, 4.0)
assert isclose(a.variance, 50 / 3)
```

| Sample | Count | Mean | M2 |
|:-------|------:|-----:|---:|
| left   | 3     | 2    | 2  |
| right  | 1     | 10   | 0  |
| merged | 4     | 4    | 50 |

The single observation in the right file has no sample variance. Dropping that file would change the mean from 4 to 2. Its contribution to M2 comes entirely from the difference between the two means: (10 − 2)² × 3 × 1 / 4 = 48.

For reproducible parallel runs, fix both the partition boundaries and the reduction tree. Merging partials as workers finish makes the last few bits depend on scheduling.""", 579),
)


# Short prompts with substantive follow-ups, not copied model completions.
DIALOGUES = (
    (r"""User: A bag contains 4 red, 3 blue and 2 green tiles. Draw three. Given exactly two colors appear, what's the chance that blue is repeated? Compare sampling with and without replacement. Prove which probability is larger.

Assistant: <think>
Without replacement each unordered triple of distinct tiles has the same probability. Exactly two colors means one pair and one singleton, and the color of the pair is unique. The counts grouped by the repeated color are
\[
 R=\binom42(3+2)=30,\quad
 B=\binom32(4+2)=18,\quad
 G=\binom22(4+3)=7.
\]
The denominator is $30+18+7=55$. An independent check by subtraction gives
$\binom93-\binom43-\binom33-4\cdot3\cdot2=84-4-1-24=55$.
The blue fraction is $18/55$.

With replacement the draws are ordered and the same physical tile may occur twice. If color $i$ has $n_i$ tiles, there are three possible positions for the singleton, $9-n_i$ choices for that tile and $n_i^2$ choices for the remaining positions. The common factor of three cancels in the conditional ratio:
\[
 \frac{3^2(9-3)}{4^2(9-4)+3^2(9-3)+2^2(9-2)}
 =\frac{54}{80+54+28}=\frac13.
\]
The denominator before cancellation is $486$ out of $9^3=729$ equally likely draws. Comparing the two conditional fractions gives $1/3-18/55=(55-54)/165=1/165$.

The difference comes from the relative weights of the colors, not the ordering convention. Without replacement the ordered count for a blue pair contains $3\cdot2$ rather than $3^2$. The corresponding correction factors for red, blue and green are $3/4$, $2/3$ and $1/2$. Thus excluding identical tiles penalizes green pairs most and red pairs least. These factors compare ordered pairs of tiles of the same color.
</think>
**With replacement** gives the larger probability: $1/3$ versus $18/55$ without replacement, a difference of $1/165$.

The condition singles out a pair, not a random tile. Without replacement, a blue pair and a nonblue singleton can be chosen in $\binom32(4+2)=18$ ways. Red has 30 such triples and green has 7. With replacement, the corresponding weights are $3^2\cdot6=54$, $4^2\cdot5=80$ and $2^2\cdot7=28$. Only in the second list does blue have exactly one third of the total weight.""", 616),
    (r"""User: 盘点前导了份流水。手持机断网重传过，同一序号只入账一次。报废品已经搬出库了，帮我算算 A、B 两个仓位各该有多少件。
序号,仓位,动作,数量
101,A,期初,38
102,B,期初,12
103,A,入库,15
104,A→B,调拨,9
104,A→B,调拨,9
105,B,出库,7
106,A,报废,2
107,B→A,调拨,4

Assistant: <think>104 去重。调拨不改总量：50 + 15 − 7 − 2 = 56。</think>
A：38 + 15 − 9 − 2 + 4 = 46。
B：12 + 9 − 7 − 4 = 10。
合计 56，与总量核对一致。

User: 实盘 A 有 45，B 有 12。用 JSON 列出差异，正数表示盘盈。

Assistant: ```json
{"A":{"book":46,"actual":45,"delta":-1},"B":{"book":10,"actual":12,"delta":2},"total_delta":1}
```

User: 如果只有一笔调拨记错，能解释吗？

Assistant: 不能。调拨不影响总数，实盘却比账面多 1。即使把 107 的数量从 4 改为 3，A 能对上，B 仍多 1。

User: 补充：105 实际发了 6 件。只改这一处呢？

Assistant: B 的账面变成 11，差异缩小到 +1；A 仍是 −1。此时总数相等，再把 107 改为 3，两仓就都对上了。

User: 能据此断定 107 记错了吗？

Assistant: 不能。盘点只能确定从 A 到 B 净调了 6 件。104 发 10 件、107 退 4 件，和 104 发 9 件、107 退 3 件，都符合实盘。先调出两笔调拨的收货扫描记录，尤其要核对 104 的两次上报有没有对应两次实物交接。""", 579),
    (r"""User: My Python reader yields (second, value) pairs from a pipe. Seconds are signed integers relative to a trigger, so some are negative. Can you yield (start, count, mean) for each nonempty interval [start, start + width), aligned to zero? I can’t buffer the readings. Flag a timestamp that goes backwards.

Assistant: ```python
def bins(rows, width):
    if width <= 0:
        raise ValueError("width must be positive")
    start = last = None
    count = total = 0
    for t, value in rows:
        if last is not None and t < last:
            raise ValueError("unsorted input")
        last = t
        key = (t // width) * width
        if key != start:
            if count:
                yield start, count, total / count
            start, count, total = key, 0, 0
        count += 1
        total += value
    if count:
        yield start, count, total / count
```

User: Show the boundary cases in pytest.

Assistant: ```python
import pytest

@pytest.mark.parametrize("rows, expected", [
    ([], []),
    ([(-1, 8), (0, 3)], [(-5, 1, 8), (0, 1, 3)]),
    ([(4, 2), (4, 4), (5, 9)], [(0, 2, 3), (5, 1, 9)]),
    ([(0, 1), (15, 2)], [(0, 1, 1), (15, 1, 2)]),
])
def test_bins(rows, expected):
    assert list(bins(iter(rows), 5)) == expected

def test_unsorted():
    with pytest.raises(ValueError, match="unsorted"):
        list(bins([(3, 8), (2, 9)], 5))
```

User: Why not use int(t / width)?

Assistant: It truncates toward zero. For t = -1 and width = 5 that gives bin 0 instead of -5. Floor division also avoids converting large integer timestamps to floats.

User: Our trigger display actually labels bins by their centers at …, −5, 0, 5, … . Does that change which bin gets −3?

Assistant: At width 5, −3 still goes to −5. The reading that moves is −2: it now belongs to the bin centered at zero. For integer seconds and odd widths use `key = ((t + width // 2) // width) * width`. Label the first output field `center` and test both sides of zero: −3, −2, 2, 3 should map to −5, 0, 0, 5.""", 580),
    (r"""User: 本地化这四条界面文案，译成日语。保留变量、换行和快捷键。
open=Open {name}
saved=Saved at {time}
quota={used} of {limit} MB used
discard=Discard changes?\nThis cannot be undone. (Esc to cancel)

Assistant: ```ini
open={name}を開く
saved={time}に保存しました
quota={limit} MB 中 {used} MB 使用中
discard=変更を破棄しますか？\nこの操作は取り消せません。（Esc でキャンセル）
```

User: 为什么 quota 调换了变量顺序？给个具体例子。

Assistant: 日语通常先说总量，再说已使用量。例如 used=32、limit=128，显示为「128 MB 中 32 MB 使用中」。变量名不变，渲染时按名称替换。

User: 如果程序只支持位置参数呢？用 Java 的格式写。

Assistant: `%2$d MB 中 %1$d MB 使用中`。传参仍是 `String.format(pattern, 32, 128)`，第二个参数先显示。

User: 校对这版德语：32 von 128 MB frei。有什么问题？

Assistant: 「frei」是剩余，不是已用。应写「32 von 128 MB belegt」。如果保留「frei」，就要改成「96 von 128 MB frei」。

User: 剩余量显示百分比，法语怎么写？给两种数值。

Assistant: 已用 32 MB 时写「Espace libre : 75 %」，已用 48 MB 时写「Espace libre : 62,5 %」。法语小数用逗号，百分号前用不换行空格。

User: 在窄屏上百分号还是掉到下一行。我们把翻译放在 JSON 里，写了 &nbsp;。

Assistant: 翻译组件按纯文本输出，不会解析 HTML 实体。在 JSON 源文件里用 Unicode 转义：

```json
{"quota_free":"Espace libre\u00a0: {percent}\u00a0%"}
```

这里传入的是已经按法语地区格式化的数字字符串，例如 `"62,5"`。如果调用方传入的值已经包含百分号，模板就只保留占位符，否则会显示两个百分号。""", 650),
    (r"""System: <tools>
[{"name":"search","description":"Return fares per passenger in local currency. Times are local.","parameters":{"type":"object","properties":{"from":{"type":"string"},"to":{"type":"string"},"date":{"type":"string","format":"date"}},"required":["from","to","date"]}},
{"name":"reserve","description":"Hold seats on a quoted departure after confirmation. No payment is taken.","parameters":{"type":"object","properties":{"offer_id":{"type":"string"},"adults":{"type":"integer","minimum":1},"children":{"type":"integer","minimum":0}},"required":["offer_id","adults","children"]}}]
</tools>

User: We're going from Elm to Bay on June 8, 2027. Two adults and a child. What's the cheapest direct train that gets us there by noon?

Assistant: <tool_call>
{"name":"search","arguments":{"from":"Elm","to":"Bay","date":"2027-06-08"}}
</tool_call>

User: <tool_response>
{"currency":"EUR","fares":["adult","child"],"trains":[
{"id":"R8","dep":"07:55","arr":"10:18","changes":1,"prices":[21,9]},
{"id":"S4","dep":"08:30","arr":"11:52","changes":0,"prices":[26,13]},
{"id":"D2","dep":"09:15","arr":"12:06","changes":0,"prices":[19,8]},
{"id":"X3","offer_id":"X3-20270608-FAM","dep":"09:40","arr":"11:35","changes":0,"prices":[31,0]}]}
</tool_response>

Assistant: <think>R8 changes once; D2 arrives late. S4: 2×26+13=65. X3: 2×31+0=62.</think>
I'd take X3. The adult fare is higher than on S4, but your child travels free, so you pay €62 instead of €65. Shall I hold three seats for two adults and one child on X3 from Elm to Bay, June 8, 09:40–11:35?

User: Yes, please.

Assistant: <tool_call>
{"name":"reserve","arguments":{"offer_id":"X3-20270608-FAM","adults":2,"children":1}}
</tool_call>

User: <tool_response>
{"status":"held","reference":"BF92","seats":["6A","6B","6C"],"expires":"2027-06-02T18:00:00+02:00"}
</tool_response>

Assistant: I've held seats 6A, 6B and 6C under reference **BF92**. No payment has been taken. The hold expires at 18:00 (UTC+2) on June 2.

User: June 2? I thought you booked us for the 8th.

Assistant: Your train leaves Elm on **June 8 at 09:40**. June 2 is the deadline to pay the €62 and keep those seats.""", 704),
    (r"""System: You are a PostgreSQL reviewer. Give a corrected query.

User: My March 2026 customer report is overstating sales. I'm using SUM(o.total - r.amount) after a left join. A single order can have several refunds. We report orders placed in March (UTC), less every refund recorded against those orders, even in April. Customers without orders should show zero.

Schema: customers(id), orders(id, customer_id, placed_at timestamptz, total), refunds(order_id, amount).

Assistant: <think>A $90 order with refunds of $20 and $5 produces rows (90,20) and (90,5). The proposed sum is 70 + 85 = 155, but the net sale is 90 - 25 = 65. An order without refunds has a null amount; subtracting null produces null and SUM ignores it. COALESCE alone fixes the second problem but not the first.

Aggregating credits by order_id makes the join one-to-one for refunded orders. A missing credit is zero. Placing the March bounds in the join condition preserves customers who have no qualifying sales. The half-open interval includes all times on March 31 without making assumptions about fractional seconds. This is an order-month report: later refunds are charged against the purchase. A cash-flow report would require a refund timestamp.

Check: A has the order above; B has none; C has two $40 orders, one fully refunded. Expected totals: A = 65, B = 0, C = 40. The sum is 105, equal to gross sales of 170 less refunds of 65.
</think>
A $90 order with two refunds of $20 and $5 contributes $70 + $85 = $155 to your sum. It should contribute $65. Aggregate refunds **by order** first. Keep the date bounds in the join so customers with no March orders survive.

```sql
WITH credit AS (
  SELECT order_id, SUM(amount) AS paid
  FROM refunds GROUP BY order_id
)
SELECT c.id,
       COALESCE(SUM(o.total - COALESCE(r.paid, 0)), 0) AS net
FROM customers c
LEFT JOIN orders o ON o.customer_id = c.id
 AND o.placed_at >= TIMESTAMPTZ '2026-03-01 00:00+00'
 AND o.placed_at <  TIMESTAMPTZ '2026-04-01 00:00+00'
LEFT JOIN credit r ON r.order_id = o.id
GROUP BY c.id;
```

Avoid SUM(DISTINCT o.total): two different $90 orders would count as one. Use both in a regression test: give only the first order the two refunds above. Expected net: $65 + $90 = $155. Add a second customer whose only order was placed at 00:00 UTC on April 1; their March total must be zero.""", 655),
    (r"""System: You are a command-line assistant. Diagnose from the transcript. Keep changes local to this project.

User: Why does my test pass from the repo but fail in CI?
$ pwd
/home/build/orbit
$ ls
pyproject.toml  src  tests  tools
$ python -m pytest -q
........ 8 passed
$ cd tools
$ python -m pytest ../tests -q
FileNotFoundError: [Errno 2] No such file or directory: 'tests/data/cities.csv'
$ head -6 ../tests/test_import.py
from pathlib import Path
from orbit import read_cities

def test_accents():
    rows = read_cities(Path("tests/data/cities.csv"))
    assert rows[0].name == "Łódź"

Assistant: The relative path starts at the process working directory. From tools it points to tools/tests/data/cities.csv. Resolve it relative to the test module instead.

```diff
-    rows = read_cities(Path("tests/data/cities.csv"))
+    path = Path(__file__).resolve().parent / "data" / "cities.csv"
+    rows = read_cities(path)
```

User: Verify both locations without changing the parent shell's directory.

Assistant: From the repository root:
```sh
python -m pytest -q tests &&
  (cd tools && python -m pytest -q ../tests)
```
The parentheses isolate the directory change. The second run starts only if the first succeeds.

User: New failure: 'ascii' codec can't decode byte 0xc5 in position 0. File starts with c5 81 c3 b3 64 c5 ba.

Assistant: Those bytes encode Łódź in UTF-8. Since the name starts at byte zero, a default DictReader would eat the first city as a header. For a headerless two-column file, keep your existing City type and read the rows explicitly:

```python
import csv

def read_cities(path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        return [City(name=name, country=country)
                for name, country in csv.reader(stream)]
```

User: Could I ignore decoding errors?

Assistant: Under ASCII, ignoring errors turns Łódź into d. The row still has two columns and the import appears to succeed. Keep strict UTF-8 decoding and assert the actual city name, not just the row count.""", 566),
    (r"""System: 你是编辑。根据采访记录核对稿件，保留事实和出处。

Q: 记录：
馆长：去年借阅 24 万册次，今年到 9 月底 21 万。去年同期是 18 万。
记者：新馆什么时候开？
馆长：东馆 4 月 6 日试开，5 月 1 日正式开馆。西馆 7 月闭馆整修，预计明年 2 月复开。
志愿者：周日延长两小时，仅限东馆阅览室，外借柜台五点照常关闭。

初稿：“全市图书借阅量同比下降 12.5%，两馆周日均可借书至晚上七时。”错在哪？

A: 21 万与 24 万分别是前三季度和全年，不能算同比。同期从 18 万升至 21 万，增幅约 16.7%。只有东馆阅览室延时，外借仍到五点。记录也没说明统计覆盖全市。

Q: 写一条标题和一句导语。

A: **前三季度借阅量同比增长约 16.7%**
据馆长介绍，今年前九个月借阅量达 21 万册次，比去年同期增加 3 万册次。

Q: 按时间整理开放安排，用 JSON。不要猜年份。

A: ```json
[
  {"馆":"东","时间":"4月6日","事项":"试开"},
  {"馆":"东","时间":"5月1日","事项":"正式开馆"},
  {"馆":"西","时间":"7月","事项":"闭馆整修"},
  {"馆":"西","时间":"明年2月","事项":"预计复开"}
]
```

Q: 标题能写成“再借三万册就能打破去年纪录”吗？

A: 先别用。“纪录”得有历年数据才能判断。按采访给的整数算，再借 3 万册次只是追平去年；如果馆长说的是四舍五入后的数，连追平的门槛也算不准。发稿前请馆方提供两个未取整的数：去年全年借阅册次、今年截至 9 月 30 日的借阅册次。""", 602),
)

# Standalone texts modeled on the genres observed after BOS, not generated samples.
TECHNICAL = (
    (r"""**Student:** My least-squares solver returns zero residual on the training points, but the coefficients change sign when I print the inputs to six decimal places. How can a perfect fit be unstable?

**Professor:** Consider the two-column design
\[
 A=\begin{pmatrix}1&1\\1&1+\epsilon\\1&1-\epsilon\end{pmatrix},
 \qquad b=\begin{pmatrix}2\\2+\delta\\2-\delta\end{pmatrix}.
\]
Write $u=(1,1,1)^T$ and $v=(0,1,-1)^T$. Since $u^Tv=0$, the two contributions to the squared error separate:
$$\|Ax-b\|_2^2=3(x_1+x_2-2)^2+2(\epsilon x_2-\delta)^2.$$
For any nonzero $\epsilon$, the minimum is zero at $x_2=\delta/\epsilon$, $x_1=2-x_2$. A perturbation of size $10^{-6}$ in $\delta$ moves both coefficients by one unit when $\epsilon=10^{-6}$.

**Student:** Would forming the normal equations help?

**Professor:** It makes the arithmetic harder. The Gram matrix has trace $6+2\epsilon^2$ and determinant $6\epsilon^2$. Its small eigenvalue is asymptotic to $\epsilon^2$, so $\kappa_2(A^TA)\sim 6/\epsilon^2$. The columns can remain distinguishable in floating point after the diagonal correction in the Gram matrix has rounded away.

**Student:** Then QR solves the problem?

**Professor:** QR avoids squaring the condition number in the algorithm. It cannot recover information that was never measured. Report the well-determined sum separately. If the contrast matters, change the design to increase the spread in the second column, or state the prior used to regularize it.

**Student:** Which prediction should I trust?

**Professor:** At a new row $(1,1+t)$ the predicted response is $2+t\delta/\epsilon$. Interpolation with $|t|\le|\epsilon|$ amplifies the error in $\delta$ by at most one. At fixed nonzero $t$, extrapolation becomes arbitrarily sensitive as the original design collapses. Take $\epsilon=10^{-6}$ and perturb $\delta$ by $10^{-6}$. At $t=\epsilon$ the prediction changes by a millionth; at $t=1$ it changes by one. Same fit, same rounding error, entirely different consequences for the forecast.""", 550),
    (r"""Question. A nearest-neighbor random walk on $\{0,1,\ldots,N\}$ moves right with probability $p$ and left with probability $q=1-p$, where $0<p<1$. Both endpoints are absorbing. Starting at $i$, find the probability of absorption at $N$ and the expected time to absorption.

Solution. Let $\tau$ be the first visit to either endpoint. Conditional on survival, a run of $N$ right steps in the next $N$ trials guarantees absorption. Thus $\Pr_i(\tau>kN)\le (1-p^N)^k$, so the mean is finite.

Write $h_i=\Pr_i(X_\tau=N)$. Conditioning on the first step and rearranging gives
\[
 p(h_{i+1}-h_i)=q(h_i-h_{i-1}),\quad h_0=0,\ h_N=1.
\]
The increments form a geometric progression with ratio $r=q/p$. Summing and normalizing,
$$h_i=\frac{1-r^i}{1-r^N}\quad(p\ne q),\qquad h_i=i/N\quad(p=q).$$

For the mean duration $m_i$, the corresponding equation contains a source term:
$$m_i=1+p m_{i+1}+q m_{i-1},\qquad m_0=m_N=0.$$
When $p\ne q$, a particular solution is $-i/(p-q)$. Adding a multiple of the harmonic function $h_i$ enforces the right boundary condition, yielding $m_i=(Nh_i-i)/(p-q)$. At zero drift the linear ansatz fails. The second difference of $m_i$ must equal $-2$, and the unique quadratic satisfying both boundary values is $i(N-i)$.

As a check, with $N=2$ and $i=1$, exactly one step is required regardless of the bias. For a second check, take $p=2/3$, $N=3$, $i=1$. Then $r=1/2$, $h_1=4/7$, and $m_1=15/7$. Both values satisfy the two original recurrences at the starting point.""", 512),
    (r"""Separating instrumental broadening from unresolved rotation

We extracted spectra in concentric elliptical annuli and measured the width of an isolated emission line near 656.3 nm. Individual exposures were put on a common logarithmic wavelength grid before combination. On this grid a small Doppler shift is approximately a translation, with $\Delta v=c\,\Delta\ln\lambda$. Interpolation correlates adjacent bins; treating them as independent narrows the formal interval on the fitted width.

In the central aperture the fitted Gaussian dispersion was 52 km s⁻¹. Calibration lines gave a local instrumental dispersion of 28 km s⁻¹. Subtracting variances leaves $52^2-28^2=1920$ in squared velocity units. The corresponding dispersion, 43.8 km s⁻¹, is an upper bound on random motions under the model, not a direct estimate of turbulence.

A spatially unresolved velocity gradient also broadens the line. Let the centroid vary as $v(x)=v_0+gx$ across the slit. For constant surface brightness and a Gaussian spatial response of standard deviation $s$, averaging over position adds $g^2s^2$ to the variance. Taking $g=60$ km s⁻¹ arcsec⁻¹ and $s=0.5$ arcsec gives
\[
 \sigma_{\rm int}=\sqrt{1920-900}=31.9\ {\rm km\,s^{-1}}.
\]
The correction would differ for a centrally concentrated source, since the relevant spatial weights are the product of the brightness profile and the aperture response.

We tested this approximation by constructing a model cube at four times the native spatial sampling, shifting a narrow template according to the measured velocity field and convolving each wavelength plane with the seeing kernel. The simulated cube was then binned and fitted with the same procedure as the observations. Convolving a map of fitted dispersions instead would omit the variance of the local centroids.

Figure 4. The solid curve shows the aperture-integrated profile. The dashed curve includes instrumental broadening and the resolved velocity gradient but no intrinsic width. Residuals in the lower panel are divided by the estimated standard deviation of each spectral bin. The two shaded intervals were excluded from the fit because they overlap weak sky lines. The shaded band around the dashed curve propagates uncertainty in the seeing. Changing s from 0.5 to 0.6 arcsec alone lowers the inferred intrinsic width from 31.9 to 25.0 km s⁻¹. This change is larger than the formal fit error of 1.8 km s⁻¹.""", 538),
    (r"""The pooled estimate points in the wrong direction

A regional freight operator ran two dispatch policies on a mixture of urban and rural routes. The dispatchers could override the proposed assignment, so the final allocation was not randomized. The outcome was whether a parcel reached the depot before the last outbound connection.

                 Standard       Express
Urban             81 / 90         19 / 20
Rural              1 / 10         12 / 80
All routes        82 / 100        31 / 100

Express has a five percentage point advantage within each stratum. Yet pooling deliveries yields a 51 percentage point deficit. The two aggregate rates answer a question about different populations: nine tenths of the standard deliveries are urban, compared with only one fifth of the express deliveries.

For a target population with urban share w, direct standardization gives

    standard: 0.90w + 0.10(1 - w) = 0.10 + 0.80w
     express: 0.95w + 0.15(1 - w) = 0.15 + 0.80w

The standardized difference is independent of w in this example. The relative risk is not. In an evenly split population it is 0.55/0.50 = 1.10, whereas in a purely rural population it is 0.15/0.10 = 1.50. An assertion that the effect is homogeneous must specify the scale on which it is measured.

Two limitations remain. First, only ten rural deliveries used the standard policy. A single additional success would double the estimated success rate in that cell. Second, urgency may influence both the override decision and the chance of reaching the depot. Adjusting for route type alone cannot remove this source of selection bias.

For the next trial we would randomize dispatch policy within route and shift, record overrides separately, and retain the original assignments for the primary comparison. If several parcels share a vehicle, uncertainty estimates must account for their common departure time.

A dispatcher asked whether shipping twice as many parcels on each vehicle would halve the variance of the estimate. Suppose the correlation between outcomes on the same vehicle is 0.20 and vehicle loads are equal. Ten parcels then have a design effect of 1 + 9 × 0.20 = 2.8. With twenty parcels the factor rises to 4.8. The effective sample size per vehicle rises from 3.57 to 4.17, not to 7.14. At a fixed number of departures, the variance therefore falls by about 14%, not 50%. A second departure carrying ten parcels would instead double the effective sample size if it were independent of the first. Whether to pay for it depends on the cost of another vehicle relative to the cost of loading ten more parcels.""", 564),
    (r"""逆流换热器的端差与可辨识性

某台逆流换热器运行稳定，热流体从 150 ℃ 降到 90 ℃，冷流体从 30 ℃ 升到 110 ℃。已知两侧均无相变，忽略散热，热侧热容量流率为 4 kW/K。有人认为冷侧出口温度超过热侧出口温度，测量结果必然有误。

这里混淆了同一端的温差和两个出口的温差。逆流布置下，冷侧出口靠近热侧入口。两端的传热温差分别为 150−110=40 K 和 90−30=60 K，沿程并未发生温度交叉。

热负荷 Q=4×(150−90)=240 kW，由能量守恒反算冷侧热容量流率为 240/(110−30)=3 kW/K。对数平均温差为
ΔTₘ=(60−40)/ln(60/40)≈49.33 K，
所以总传热系数与传热面积的乘积 UA≈4.87 kW/K。

仅凭这组稳态数据，不能把传热能力下降归因于某一侧结垢。管内对流、管壁导热、管外对流和污垢热阻以串联形式进入总热阻。即便知道面积，也只能由一次工况反推出它们的总和。

可在冷侧流量固定时改变热侧流量。若热侧换热系数满足 h=Cṁ⁰·⁸，且其余热阻近似不变，以 1/(UA) 对 ṁ⁻⁰·⁸ 作图，应得到一条直线。斜率反映热侧对流的贡献，截距仍包含冷侧、壁面及污垢各项，不能直接当作污垢热阻。

现场复核时，冷侧流量计独立测得的热容量流率为 2.85 kW/K。按这个读数，冷侧只吸收了 228 kW，比热侧少 12 kW，相当于热侧负荷的 5%。先把四支温度探头的记录和流量读数对齐到同一稳态时间窗，再查仪表偏差和散热。若仍用前面反算的 3 kW/K 去做热平衡，两侧必然都是 240 kW，哪怕流量计从头到尾都没接上。""", 623),
    (r"""標本化周波数を変えると、なぜピークが移動するのか。

回転機の振動を測定したところ、標本化周波数が 48 kHz のときに 17 kHz、44.1 kHz のときに 13.1 kHz の鋭いピークが現れた。回転数と負荷は一定で、センサーも交換していない。

入力に 31 kHz の成分が含まれていると仮定すると、二つの測定結果を同時に説明できる。実数の正弦波を等間隔に標本化した場合、周波数 f と fs−f は、初期位相を適切に選べば同じ標本列を与える。したがって 48−31=17、44.1−31=13.1 となる。

ただし、この一致だけで発生源を特定したことにはならない。まずセンサーと増幅器の帯域を確認し、標本化周波数を 96 kHz に上げて再測定する。仮説が正しければ、今度は折り返しのない 31 kHz にピークが現れるはずである。

注意すべき点はフィルターの位置である。いったん標本化してしまうと、折り返した成分と実際に存在する 17 kHz の成分を、後段のデジタルフィルターだけで分離することはできない。

追加試験では、標本化周波数を固定したまま入力周波数を少しずつ上げる。例えば 48 kHz で記録しながら、信号発生器の出力を 30 kHz から 32 kHz まで掃引すれば、見かけのピークは 18 kHz から 16 kHz まで逆向きに移動する。ただし、この試験で確認できるのは測定系が折り返しを生じることまでである。回転機が実際に 31 kHz の振動を出しているかどうかは、96 kHz で収録した実機のデータで判断する。さらにセンサーの代わりに終端抵抗をつないでも同じ線が残るなら、機械を分解する前に増幅器への電気的な回り込みを調べる。""", 566),
    (r"""Commissioning note: phase-sensitive detection of a weak optical signal

The detector output is modeled as v(t) = A cos(ωt + φ) + b + n(t), where b varies slowly compared with one modulation period. The reference generator supplies two unit-amplitude waveforms, cos(ωt) and −sin(ωt). Multiplying by each reference and averaging over an integer number of periods gives X = A cos φ / 2 and Y = A sin φ / 2 for constant b and zero noise. The minus sign in the second reference sets the phase convention.

During alignment the instrument reported X = −3.0 mV and Y = 4.0 mV. With the normalization above, the peak amplitude is 2√(X² + Y²) = 10.0 mV and the phase is atan2(4,−3) ≈ 126.87°. Taking the ordinary arctangent of Y/X would place the signal in the wrong quadrant. Check whether the front panel already applies a factor of two or reports RMS amplitude before comparing these values with a scope trace.

A small frequency mismatch changes the result qualitatively. For a rectangular integration window of duration T, the difference-frequency term is multiplied by sin(πΔfT)/(πΔfT). Its phase corresponds to the midpoint of the window. An offset of 0.25 Hz over a four-second acquisition is sufficient to null this term entirely. Lengthening the integration time is therefore counterproductive if the two oscillators drift apart.

The magnitude display also reads positive with the shutter closed. If the two quadratures are independent, zero-mean Gaussian variables with equal variance σ², their radius has a Rayleigh distribution with mean σ√(π/2). Subtracting that mean from every reading is not a general bias correction. For repeated measurements at a stable phase, average the signed quadratures first and compute the magnitude once.

A useful diagnostic is to reverse the optical modulation while leaving the electrical reference unchanged. The optical contribution changes sign; coherent pickup from the reference cable does not, provided that the reversal leaves the coupling path intact. Half the difference of the complex readings isolates the reversing component. Half their sum estimates the stationary background. Perform this subtraction before converting to polar coordinates: phase angles that straddle the branch cut cannot safely be averaged as ordinary real numbers. For a drifting baseline we used four equally spaced readings in the order +, −, −, +. With Z = X + iY, the estimator (Z₁ − Z₂ − Z₃ + Z₄)/4 cancels both a constant offset and a linear drift. Discard the settling interval after each switch; the sign pattern does not cancel a transient tied to the switch itself.""", 570),
    (r"""Ausgleichung eines geschlossenen Nivellementzuges

Beim geometrischen Nivellement wurde der Ausgangspunkt A über die Zwischenpunkte B und C erneut erreicht. Die beobachteten Höhenunterschiede betragen +2,438 m, −0,716 m und −1,710 m. Die Summe sollte für einen geschlossenen Zug null sein. Der Widerspruch beträgt somit +12 mm.

Für die Teilstrecken von 0,8 km, 1,2 km und 2,0 km werden unabhängige Beobachtungen mit Varianzen proportional zur Streckenlänge angenommen. Die Gewichte sind daher umgekehrt proportional zur Länge. Gesucht sind Verbesserungen vᵢ, für die die gewichtete Quadratsumme minimal wird und die Bedingung Σvᵢ = −12 mm erfüllt ist.

Aus der Lagrange-Funktion
L = Σ(vᵢ² / sᵢ) + 2λ(Σvᵢ + 12)
folgt vᵢ = −λsᵢ. Mit einer Gesamtlänge von 4,0 km ergibt sich λ = 3 mm/km. Die Verbesserungen lauten −2,4 mm, −3,6 mm und −6,0 mm. Nach der Ausgleichung erhält man die Höhenunterschiede +2,4356 m, −0,7196 m und −1,7160 m.

Die zusätzlichen Dezimalstellen dienen nur der rechnerischen Kontrolle. Sie bedeuten nicht, dass die Höhen auf ein Zehntelmillimeter genau bestimmt wurden. Insbesondere liefert eine einzige unabhängige Bedingung kaum eine Grundlage für die Beurteilung der Zuverlässigkeit einzelner Messungen.

Ein grober Fehler kann sich auf alle drei ausgeglichenen Abschnitte verteilen. Zur Kontrolle empfiehlt sich eine weitere direkte Verbindung zwischen zwei Punkten des Netzes. Erst der Vergleich mehrerer Schleifenschlüsse erlaubt es, verdächtige Strecken separat nachzumessen.""", 512),
)


PRACTICE = (
    (r"""《南津行舟記》卷下校勘札記

「自石門而南，行十三里，至白沙渡。」甲本作「十三」，乙、丙兩本同作「三十」。舊校以二本合證，徑改甲本。今按：乙本第十四葉末行脫「潮退始可涉」五字，丙本亦脫；乙本補刻之「涉」字誤入次行「舟」字之下，丙本所收旁注位置恰與之合。丙本當出於乙本補刻之後，未可據本數定是非。

里數尚有內證。上文云「辰初發石門，巳正泊白沙」，下文又云「是日逆風，兩岸牽挽，時不及五里」。然而「時」究指一時辰，抑泛言一段時間，未可遽定。且「泊白沙」未必即抵渡口，故不宜據此推算行程，反改正文。

另檢沿江舊圖，石門與白沙之間有上下兩渡，同名而異地。圖旁小字注「下渡去上渡十七里」。十三與三十之差適為十七，疑兩讀所指本非一處。今仍底本作「十三」，出校存異，俟得別本或同時行旅日記再考。

附記：此次覆核所據乙本有初印、後印兩部。初印本版心下方「水」字末筆完好，後印本已有斷痕，兩部字行及魚尾位置悉同，當屬同版異印，不另立本號。凡補版所改而初印可辨者，校記分稱「乙初」「乙後」；殘損漫漶之字則注「闕」，不與原刻空格混同。卷末舊跋所署年月僅為抄跋之時，不據以推定全書刊年。校記擬作：「十三，乙、丙作三十。按舊圖白沙有二渡，相去十七里，未詳此指何渡。」二渡之說僅出圖注，故不逕增「上」字於「白沙」之前。""", 545),
    (r"""Compte rendu de la fouille du secteur nord

La tranchée de fondation du mur M12 recoupe le remblai 204 et le sol de terre battue 207. Une mince couche de mortier, conservée au pied du parement oriental, recouvre à la fois le comblement de la tranchée et la surface du sol. Elle ne passe pas sous la première assise. Il s'agit donc probablement d'un dépôt lié à la mise en œuvre du mur et non du lit de pose d'un pavement antérieur.

Deux monnaies ont été recueillies dans le remblai 204. La plus récente a été frappée en 1642. Sous réserve d'une intrusion ultérieure, cette date fournit un terminus post quem pour le dépôt du remblai, puis pour le creusement de la tranchée. Elle ne date ni la construction initiale du bâtiment ni l'abandon de la pièce.

Le mobilier du puits P3 pose un autre problème. Les fragments d'un même pichet proviennent de trois niveaux séparés par des lentilles de sable. Les cassures se raccordent sans lacune et ne portent aucune trace de roulage. Ce remontage suggère un comblement rapide, mais il pourrait aussi résulter du rejet successif de déblais prélevés dans un même dépotoir.

Pour départager ces deux hypothèses, il faudra comparer les traces d'altération des surfaces de fracture et examiner en lame mince les contacts entre les couches. Une croûte de battance continue indiquerait que le sommet du premier dépôt est resté exposé avant l'apport suivant.

Enfin, le plan publié jusqu'ici fait passer la canalisation C8 sous le mur M12. La coupe montre au contraire que le conduit traverse une ouverture ménagée après la construction du mur : les briques sont taillées, les joints interrompus et le mortier de reprise déborde sur les parois du conduit. Sur le relevé de la coupe est, on distinguera le percement (US 231) du calage du conduit (US 232). La date de fabrication des briques remployées dans le calage ne donne pas celle du percement. La légende du plan sera corrigée en conséquence.""", 532),
    (r"""الفرق بين تسليم العمل وقبوله في الترجمة التحريرية

ورد في المسودة: «تبدأ مهلة المراجعة عند قبول النسخة النهائية». غير أن النص الأصلي يميز بين اللحظة التي يضع فيها المترجم الملف تحت تصرف المحرر واللحظة التي يقر فيها المحرر بمطابقته للمواصفات. وإذا استعملنا لفظ «القبول» في الموضعين أصبحت المراجعة لاحقة للقرار الذي يفترض أن تستند إليه.

الصياغة المقترحة: «تبدأ مهلة المراجعة من تاريخ تسلّم هيئة التحرير النسخة المعدّة للنشر، وتنتهي بإبلاغ المترجم بقرارها في شأن القبول أو بطلب تعديلات محددة».

ويلاحظ هنا أن «التسليم» يصف فعل المرسل، أما «التسلّم» فيصف فعل المتلقي. وقد يقع الفعلان في يومين مختلفين إذا أُرسل الملف في المساء ولم يُفتح إلا في صباح اليوم التالي.

أما عبارة «النسخة النهائية» فتوحي بأن باب التعديل قد أُغلق. لذلك استُعيض عنها بوصف يحدد الغرض من النسخة ولا يستبق نتيجة المراجعة.""", 512),
    (r"""Act II, scene 3 • Deputy stage manager’s prompt copy

Correction for tonight: strike “garden” as the cue for LX48. She got to that line a whole bar early in both runs. LX47 stays on the conductor.

Page 62, top. Stand by sound 18 and LX47 through 48.

Page 62, bottom. On the second knock, call S18 GO. The first knock comes from the actor behind the flat; the recorded reply should sound farther away. If the practical door sticks, do not repeat the effect. Wait for the latch to move before bringing up the strip of light along the threshold.

Page 63, bar 114. The conductor gives four beats in silence. Take LX47 on the upward sweep into the fourth beat, not on the downbeat of 115. The six-second crossfade is timed to reveal the empty chair just as the strings re-enter. The chair should be visible in silhouette before the face of the clock can be read.

Page 64. Stand by the revolve. Watch her fingers, not the floor. As soon as the letter leaves her hand: LX48 GO. This is a snap to the window special, not a full blackout. The audience must see the envelope lying where the next visitor will put his foot. The earlier version made his discovery look accidental; the director now wants us to know what he is about to do.

Changeover. The return to the kitchen is covered by twelve bars of music. The first eight may be repeated on the conductor's signal. If a repeat is needed, tell the followspot operator before the violin pickup so the entrance is not anticipated. Keep the kitchen practical at its previous level until the actor touches the switch.

Continuity note: the envelope used in Act III is the duplicate with the torn corner. The address faces the audience when it is pinned above the mantelpiece. The intact envelope goes back into the writing desk during the interval.

Amendment after the dress rehearsal. The offstage clock is now wound by the actor playing the visitor. Its first chime is live; sound 19 supplies the remaining five. Count from the impact of the hammer, not from the start of the winding action. The pause after the sixth stroke belongs to the actor. Do not use it as a cue for the next scene.

Please transfer the pencil marks to the touring copy. The venue cue numbers differ, but the bar numbers refer to the same piano reduction. Keep the original signed cue sheet with the score until both copies have been checked against the final dress rehearsal recording.""", 533),
    (r"""Violins I and II, rehearsal letter F

In the first edition the slur in bar 86 begins over the second quaver. The engraved parts place it over the first. The difference is audible: in the score the first note completes the preceding figure, whereas in the parts it becomes an accented upbeat to the next phrase. Use the reading in the score for the first statement. At the reprise the bass line has changed and the first note belongs to the new harmony. Keep the longer slur there.

Violas, bars 91–94. The repeated E is a suspension across the change of bass. Do not make a fresh attack on each tied note merely because the lower strings change bows. Stagger the bow changes by desk. The resolution to D should be audible without a swell; the oboe takes over that pitch and needs room to color it.

Horns in F. The written G in the second part sounds as C. At letter H it doubles the cellos at the octave, not the bassoons. Tune the open fifth with the cellos before adding the third in the clarinets. The chord changes function under the held note, so an adjustment that sounds clean in isolation may be conspicuous once the inner parts move.

At the transition from 6/8 to 3/4 the quaver remains constant. The conductor will give two dotted crotchets in the old bar and three crotchets in the new one. At dotted crotchet = 60 the new crotchet is 90, not 60. The bar lasts two seconds on either side of the change.

For the final run, begin four bars before F with the basses alone. Add the violas on the repeat, then the winds. When the first violins return, listen for the release of the suspension rather than the peak of the melody. The balance is right when the change of harmony remains clear with the tune played at full strength.

The printed diminuendo ends at the double bar. Extending it through the rest of the cadence leaves the pizzicato bass without a clear point of arrival. For the recording, mark the last sustained note with its full value and leave the release to the conductor. There will be a separate take of the closing chord for the edit; match the bow distribution and the seating of the brass to the preceding take. The editor needs the decay in the room as well as the attack of the final sustained string chord.""", 512),
    (r"""Informe de conservación. Retrato sobre lienzo

El examen con luz rasante revela una deformación en diagonal que parte del ángulo inferior izquierdo. La trama se desvía en la misma dirección, mientras que los hilos de la urdimbre conservan una separación casi regular. En el reverso se distinguen dos series de orificios de clavado. La segunda atraviesa una franja de pintura que hoy queda oculta tras el borde del bastidor.

La radiografía muestra que el contorno de la manga continúa más allá del límite visible. Esta observación es compatible con una reducción del formato, pero no demuestra que toda la superficie doblada estuviera destinada a quedar a la vista. En el borde superior la preparación cubre incluso la zona reservada al clavado original.

Bajo radiación ultravioleta se observa una fluorescencia verdosa bastante uniforme, interrumpida por manchas oscuras en la mejilla y el cuello. En una de ellas la pincelada cubre parcialmente los bordes de una grieta. La superposición permite situar esa intervención después de la formación de la grieta. La ausencia de fluorescencia, por sí sola, no permite fechar el retoque.

Se propone documentar por separado los límites de la tela, de la preparación y de la capa pictórica. Antes de modificar el formato conviene comparar los cuatro márgenes con las fotografías anteriores al último cambio de bastidor. La eventual recuperación de la manga no justifica reconstruir por analogía una parte del fondo para la que no se conserva evidencia material.

En la ficha de estado se emplearán símbolos distintos para las pérdidas de color, los levantamientos y los antiguos rellenos. Los tres fenómenos coinciden en la parte inferior del cuadro, pero requieren decisiones diferentes. Se adjuntará una imagen de detalle con escala y una toma general que permita localizar el fragmento sin recurrir a las coordenadas del marco actual. La esquina inferior izquierda de la tela, y no la del marco desmontable, servirá de origen para las medidas. Así podrá cotejarse el mapa de daños con una nueva fotografía aunque cambie el enmarcado.""", 558),
    (r"""Royalty reconciliation for the autumn statement

The agreement pays the illustrator 6% of the publisher's net receipts on the first 5,000 copies sold and 8% thereafter. The threshold is cumulative across printings, but excludes complimentary copies. The higher rate applies only to units above the threshold. Returns reverse the royalty originally credited on the returned units.

At the end of June, net sales stood at 4,760 copies. The July invoice shows 400 copies at $12 net per copy. In September the distributor returned 60 copies from an identified spring shipment for which the publisher had received $10 per copy. The warehouse also sent 25 review copies to booksellers without charge.

The July sale crosses the threshold after 240 copies. The royalty on those copies is 240 × $12 × 0.06 = $172.80. The other 160 copies earn $153.60. The September credit belongs to the lower rate, so the deduction is 60 × $10 × 0.06 = $36.00. Net royalties for the period are $290.40, and closing sales are 5,100 copies.

The distributor's summary shows only 340 additional paid copies. Applying the two rates directly to that number would silently treat the returns as cancellations of the most recent sales. It would also assign the July selling price to copies invoiced in the spring. Neither assumption agrees with the contract or the credit note.

An advance of $250 remained unrecouped at the beginning of the period. With no other charges, the amount payable is $40.40. The illustrator’s ledger should show a $290.40 royalty credit and a separate $250 recoupment. Replacing the earned amount with the cash payment would understate cumulative earnings on the next statement.

One remaining discrepancy concerns the foreign edition. The rights department included a translation license fee in the same receipts column as domestic book sales. The subsidiary rights clause allocates a share of that fee independently of the per-copy royalty. No sales figures are available from the licensee, and the license itself conveys no information about the number of copies actually distributed. Move the fee to a separate schedule and do not convert it to equivalent units by dividing by the domestic list price.

Before releasing the statement, attach the spring invoice to the return authorization so the lower rate can be traced without reopening the prior accounting period. The $40.40 payable above covers domestic sales only. Keep the license payment open until the rights desk supplies the contract split and the remittance currency.""", 532),
    (r"""口述史整理：同一班末班车的三个时间

第一位受访者说：“那年腊月我在车站值夜班，八点半吹哨，等运煤的车让了道，我们才开出去。”第二位受访者是沿线的邮递员：“八点一刻我就把邮袋交给了押运员，车上连盏灯都没有了。”第三位受访者坚持列车是九点过后离开的，因为他听见了广播里的整点报时。

整理初稿将三段话合并为“列车原定八点半开，因货车晚点推迟到九点”。复核录音后，这句话必须拆开。值班员只说吹哨，没有说那是发车信号；邮递员说的“车上”指的是站外接驳的邮车；听到报时的人在下游六公里的道口，看到的是列车通过，不是始发。

站务日志在当日二十时二十八分记有“闭塞请求”，二十时四十六分记“邻站承认”。发车栏却有一道斜线，与次页同一位置的记号相接。把两页摊平才看清，原来是装订前画的废栏线。不能把它解释成当晚停运。

后来找到的道口交接簿上，确有一条“二十一时零七分，客车尾灯不明”的记录，记录旁边还有一个“同”字。转录稿把这个“同”字放在车次栏。调出底片，才看清竖线在字的左边，那里其实是签名栏。同的是值班人，车次一格从头到尾都是空的。

定稿保留三段原话，分别注明说话人的位置。编者按只列出可以互证的先后关系，不为始发时间补写一个看似准确的分钟数。未能核实的车次，在附录中暂列存疑。""", 532),
)


# Adapted from NVIDIA Corporation, Nemotron-SFT-Multilingual-v1, CC BY 4.0 rows only.
# https://huggingface.co/datasets/nvidia/Nemotron-SFT-Multilingual-v1
# https://creativecommons.org/licenses/by/4.0/
# Rewritten questions and new solutions, examples, and checks. Each row: 1023 tokens + BOS.
NEMOTRON = (
    r"""User: 桌面上有十张牌，牌面为 1,2,2,3,4,5,6,7,7,8。每轮先挑走一张 x，剩余牌面之和为 s，再按十进制乘积 x·s 的各位数字各拿走一张对应的牌。若牌不够，该轮失败。恰好三轮清空，依次挑的三个 x 组成哪些三位数？相同牌面不区分，不能在乘积里跳过 0。请给出能复核的穷举，并说明为什么不会漏解。

Assistant: <think>
The state is a multiset, not a set. A move consumes one chosen digit and an entire product, computed once. With ten cards the first product is at most 8×45=360. Every move removes at most four cards. If six cards remain with two moves left, the next product must leave a feasible final hand. The last move is particularly restrictive: all remaining cards except the chosen digit must spell their own sum times that digit, in some order. A digit sum is congruent to its number modulo nine; this supplies an independent necessary test.
</think>

答案是 **273**。先核对这条路径：

|轮次|挑走|余和|乘积|本轮结束后|
|---:|---:|---:|---:|:---|
|1|2|43|86|1 2 3 4 5 7 7|
|2|7|22|154|2 3 7|
|3|3|9|27|空|

枚举时将手牌写成升序元组。递归返回所有可行的后缀，不要用全局 visited 跳过另一个前缀到达的相同局面。

```python
from functools import cache

@cache
def solve(cards, k):
    if k == 0:
        return ("",) if not cards else ()
    if not 2*k <= len(cards) <= 4*k:
        return ()
    ans = []
    for x in sorted(set(cards)):
        rest = list(cards)
        rest.remove(x)
        product = x * sum(rest)
        for d in map(int, str(product)):
            if d not in rest:
                break
            rest.remove(d)
        else:
            for tail in solve(tuple(rest), k-1):
                ans.append(str(x) + tail)
    return tuple(ans)

hand = (1,2,2,3,4,5,6,7,7,8)
assert solve(hand, 3) == ("273",)
```

每个合法方案的首位必在循环中。首位确定后，乘积唯一，删除顺序不影响剩余重数；只有某位所需张数超过库存，才会触发 break。反过来，进入 for...else 的分支确实删完了乘积的每一位。对剩余轮数归纳，就得到完备性和正确性。

最后一轮还可以手算验算。若挑走 x 后的牌面之和是 s，它们必须恰是 xs 的各位，故 (x−1)s ≡ 0 (mod 9)。这里 x=3、s=9，条件成立。不过同余只能排错，不能代替逐位比对。例如剩下 3、1、8 时选 3，余和仍是 9，乘积需要 2 和 7，显然拿不到。

再看一个容易漏掉的分支：第一轮若挑 4，余和为 41，乘积是 164。此时唯一的 4 已经挑走，哪怕原始牌堆里确实有 1、6、4，这一步仍不合法。若用集合差集实现删除，重复的 2 和 7 又会被一次全部消掉。上面的代码每次只移除一个副本，因此既不会透支，也不会多删。

此外，最后若只剩一张牌，取走后乘积是 0，仍须再删一张 0；因此不能把这种情况当作成功。这也解释了剪枝的下界 2k。""",

    r"""User: Due urne A e B contengono cinque palline ciascuna. In A sono tutte rosse; in B una sola è bianca. A ogni turno lancio una moneta equa per scegliere l'urna e ne estraggo una pallina a caso, senza reinserirla. Mi fermo appena un'urna si svuota. Con quale probabilità la bianca è ancora in B? Se la vedo rimasta, quanto è probabile che la partita sia durata esattamente otto turni?

Assistant: <think>
Pre-shuffle each urn independently of the coin tosses. The position of the white ball is uniform on 1 through 5. Survival requires A to finish first, and the stopping draw must come from A. Count the earlier tosses, then weight each path by the fraction of positions in B that are still hidden. Conditioning on survival favors short games, even among the paths where A wins.
</think>

Sia K il numero di estrazioni da B quando si svuota A. Se invece termina prima B, la bianca è già uscita e il contributo è nullo. Scriviamo S per l'evento «la bianca resta nell'urna».

Per k da 0 a 4, il quinto prelievo da A deve cadere al turno 5+k. Nei primi 4+k turni occorrono quattro A e k B, in qualsiasi ordine: nessuna delle due urne può essersi svuotata prima. Dunque

\[
P(S, K=k, A\text{ prima})
=\binom{4+k}{k}\,2^{-(5+k)}\frac{5-k}{5}.
\]

Il fattore finale tiene conto del colore. Per esempio, se B è stata scelta tre volte, la probabilità che tutte e tre le palline siano rosse è
\(4/5\cdot3/4\cdot2/3=2/5\), non \((4/5)^3\).

| k | turni | sequenze di urne | probabilità congiunta |
|--:|------:|-----------------:|----------------------:|
| 0 | 5 | 1  | 8/256 |
| 1 | 6 | 5  | 16/256 |
| 2 | 7 | 15 | 18/256 |
| 3 | 8 | 35 | 14/256 |
| 4 | 9 | 70 | 7/256 |

La somma è **63/256**. Otto turni corrispondono alla riga k=3; dividendo per la somma, otteniamo

\[
P(T=8\mid S)=\frac{14/256}{63/256}=\boxed{\frac29}.
\]

Un controllo indipendente usa la ricorsione. Sia p(a,b) la probabilità di successo se restano a rosse in A e b palline in B, inclusa la bianca. Allora p(0,b)=1 per b positivo e p(a,1)=p(a−1,1)/2: scegliere B in questo caso fa perdere subito. Per b maggiore di uno,

\[
p(a,b)=\tfrac12 p(a-1,b)+\frac{b-1}{2b}p(a,b-1).
\]

Il ramo in cui esce la bianca ha valore zero. La ricorsione restituisce p(5,5)=63/256.

Perché non basta dividere per due la probabilità di non scegliere la bianca in cinque estrazioni? Il numero di prelievi da B non è fissato. Se si svuota A al quinto turno, B è intatta; se A vince al nono, in B resta una sola pallina. I due esiti hanno pesi diversi anche a parità di vincitore.

Come verifica, sommando senza il fattore relativo al colore si ottiene
\[
 \frac{1}{32}+\frac5{64}+\frac{15}{128}
 +\frac{35}{256}+\frac{70}{512}=\frac12,
\]
come impone la simmetria fra le urne.

Questa seconda verifica di normalizzazione non richiede alcuna ipotesi sul colore delle palline estratte.""",

    r"""User: Sea ABCD un cuadrado de lado a>0. Para un punto P cualquiera del plano defino
\[
 f(P)=\frac{PA+PB}{PC+PD}.
\]
¿Es cierto que los extremos se alcanzan en los puntos medios de los lados opuestos? Quiero una prueba que también cubra el exterior del cuadrado. ¿Qué cambia si ABCD es un rectángulo de base AB y altura BC?

Assistant: No. En el punto medio de CD la razón vale \(\sqrt5\), mientras que en C vale \(1+\sqrt2\), que es mayor. Podemos determinar **todo el intervalo de valores** sin derivar la función.

Escribamos \(AB=CD=a\), \(BC=DA=b\) y \(h=\sqrt{a^2+b^2}\). La desigualdad de Ptolomeo para cuatro puntos cualesquiera del plano da

\[
\begin{aligned}
 PA\cdot CD &\le PC\cdot AD+PD\cdot AC,\\
 PB\cdot CD &\le PC\cdot BD+PD\cdot BC.
\end{aligned}
\]

Al sumar, los coeficientes de PC y PD resultan iguales:
\[
 a(PA+PB)\le (b+h)(PC+PD).
\]
El denominador es al menos a por la desigualdad triangular. Por tanto, \(f(P)\le (b+h)/a\). La reflexión respecto de la recta que une los puntos medios de AD y BC intercambia el numerador y el denominador, de modo que
\[
 \boxed{\frac{h-b}{a}\le f(P)\le\frac{h+b}{a}}.
\]
Aquí hemos usado \((h-b)(h+b)=a^2\).

**Igualdad.** En C y D se obtiene el extremo superior; en A y B, el inferior. Pero hay infinitos puntos más. Identifiquemos el plano con los complejos. Para P distinto de C y D, la transformación
\[
 w(z)=\frac{z-C}{z-D}
\]
convierte la primera desigualdad, tras dividir por \(PD\cdot AD\), en
\[
 |w(P)-w(A)|\le |w(P)|+|w(A)|.
\]
Esto se verifica restando las fracciones: el módulo de la diferencia es \(PA\cdot CD/(PD\cdot AD)\). La igualdad exige que w(P) esté en la semirrecta opuesta a w(A). Para la segunda desigualdad se sustituye A por B.

Como A y B ven el segmento CD bajo el mismo ángulo orientado, w(A) y w(B) están en la misma semirrecta. La condición común equivale a que P se encuentre en el arco abierto CD que no contiene a A ni a B: desde allí el ángulo inscrito es suplementario y cambia la orientación. Incluyendo los extremos, **todo ese arco cerrado** maximiza f. Por reflexión, el arco AB que no contiene a C ni a D la minimiza.

Para el cuadrado, b=a y los límites se reducen a \(\sqrt2-1\) y \(\sqrt2+1\). Si restringimos P al cuadrado cerrado, los interiores de ambos arcos quedan fuera y sobreviven únicamente los cuatro vértices. Finalmente, f es continua a lo largo del segmento BC, que une un mínimo con un máximo. Por el teorema del valor intermedio no queda ningún hueco entre las dos cotas.

Como comprobación, fijemos A=(0,0), B=(1,0), C=(1,1) y D=(0,1). El punto más alto de la circunferencia es
\(P=(1/2,(1+\sqrt2)/2)\).
Por simetría PA=PB y PC=PD. Al elevar la razón al cuadrado se obtiene
\[
 f(P)^2=\frac{2+\sqrt2}{2-\sqrt2}=3+2\sqrt2.
\]
Por tanto también se alcanza el máximo fuera del cuadrado. No es un extremo aislado. Hay infinitos ejemplos.""",

    r"""User: Beim verkürzten Collatz-Verfahren steht D für x → x/2 bei geradem x und U für x → (3x+1)/2 bei ungeradem x. Gesucht ist die kleinste Startzahl x ≥ n mit einem vorgegebenen Präfix aus U und D. Zusätzlich muss x modulo 20 in {1, 9, 13, 17} liegen. Wie vermeide ich eine Suche ab n? Auch unlösbare Fälle sollen erkannt werden.

Assistant: <think>
A prefix of length k fixes exactly one residue modulo 2^k. Shifting the start by that modulus preserves every earlier parity and changes the current value by an odd power of three or by one. Hence one more bit always suffices. The second modulus is not coprime to the first; enumerating one short cycle avoids an invalid modular inverse.
</think>

Nach k Schritten seien die möglichen Startwerte
\(x=r+2^k t\) mit \(0\le r<2^k\). Der Wert nach diesen Schritten ist
\[
 y(t)=v+3^u t,
\]
wobei u die bisherige Zahl der U-Schritte ist. Anfangs gilt r=v=u=0. Weil der Koeffizient von t ungerade ist, wechselt die Parität von y bei jedem Inkrement von t.

Passt v nicht zum nächsten Zeichen, erhöhen wir r um \(2^k\) und v um \(3^u\). Damit ist die geforderte Parität erreicht. Danach betrachten wir nur noch gerade Verschiebungen relativ zum neuen Vertreter. Die Division durch zwei hebt diesen Faktor zwei auf, bei U kommt zusätzlich der Faktor drei hinzu.

```python
from math import gcd

def first(n, word):
    r, m, v, a = 0, 1, 0, 1
    for c in word:
        if c not in "UD":
            raise ValueError(c)
        if (v & 1) != (c == "U"):
            r += m
            v += a
        if c == "U":
            v = (3*v + 1) // 2
            a *= 3
        else:
            v //= 2
        m *= 2

    x = n + (r - n) % m
    for _ in range(20 // gcd(20, m)):
        if x % 20 in {1, 9, 13, 17}:
            return x
        x += m
    return None
```

Der erste Kandidat ist der kleinste passende Wert ab n ohne die Zusatzbedingung. Danach wiederholen sich die Reste nach genau \(20/\gcd(20,m)\) Versuchen. Für mindestens zwei Schritte sind das nur fünf. Die Schleife prüft aufsteigend, also ist der erste Treffer optimal. Ein mit D beginnendes Wort scheitert immer, denn alle erlaubten Reste sind ungerade.

**Beispiel.** Für das Wort UDD sind die möglichen Startwerte genau 5 modulo 8. Mit n=110 ist der erste Vertreter 117. Seine Folge beginnt mit 117 → 176 → 88 → 44. Der Rest modulo 20 beträgt 17 und ist erlaubt. Für n=118 beginnt die Prüfung dagegen bei 125; dessen Rest 5 ist verboten. Erst 133 liefert den Rest 13.

```python
assert first(110, "UDD") == 117
assert first(118, "UDD") == 133
assert first(1, "D") is None
assert first(1, "UU") is None
```

Die letzte Zeile zeigt, warum die erste Parität allein nicht genügt. Nach zwei U-Schritten muss der Startwert 3 modulo 4 sein. Alle vier zulässigen Klassen sind aber 1 modulo 4. Für lange Wörter wächst die Bitlänge der Zwischenwerte linear mit der Wortlänge; die Zahl der Rechenoperationen darf deshalb nicht mit der Laufzeit in Bitoperationen verwechselt werden.

Ein weiterer einfacher Test folgt direkt aus der Periodizität: Für UDD wiederholt sich die Menge der zulässigen Startwerte nach kgV(8,20)=40. Daher gilt in Python: `first(150, "UDD") == 157`.""",

    r"""User: 英小文字列 S を長さ 1 または 2 の連続した部分に分けます。各文字は必ず一度だけ使います。未登録の部分は 1 点、登録済みの部分は次元 d（2 以上 7 以下）に応じて
\[
 v(d)=\left\lfloor\frac{d!}{2^{d-1}}+\frac{d(d-1)}2\right\rfloor
\]
点です。同じ文字列が複数回登録されたときは最大値を採用します。最大得点と、その得点になる分割の個数を求めてください。個数は 998244353 で割った余りで構いません。

Assistant: 同じ得点なら左から取る、という規則でも失敗します。S = abcd として、ab に d=3、bc と cd に d=4 を登録します。得点は順に 4、9、9 です。左側の最高点 bc を先に取ると a|bc|d の 11 点にしかなりません。ところが ab|cd は 13 点です。候補の出現箇所が重なっていても、採用できるのは互いに重ならない部分だけです。

先頭 i 文字の最適値を best[i]、最適な分割数を ways[i] とします。最後の部分の長さ k だけに注目すれば、その直前で分割した結果を利用できます。末尾が異なる二つの集合は重複しないため、同点のときだけ個数を足します。

```python
from math import factorial

def segment(s, rules):
    mod = 998244353
    score = {}
    for p, d in rules:
        v = factorial(d) // (1 << (d-1)) + d*(d-1)//2
        score[p] = max(score.get(p, 1), v)

    n = len(s)
    best = [0] * (n+1)
    ways = [1] + [0] * n
    for i in range(1, n+1):
        for k in (1, 2):
            j = i-k
            if j < 0:
                continue
            x = best[j] + score.get(s[j:i], 1)
            if x > best[i]:
                best[i], ways[i] = x, ways[j]
            elif x == best[i]:
                ways[i] = (ways[i] + ways[j]) % mod
    return best[n], ways[n]
```

空文字列の分割は何も選ばない 1 通りです。ここを 0 にすると、得点が正しくても個数はすべて 0 になります。剰余を取るのは個数だけで、得点には適用しません。

```python
assert segment("abcd", [("ab",3),("bc",4),("cd",4)]) == (13,1)
assert segment("aaa", [("aa",2),("aa",2)]) == (3,3)
assert segment("", []) == (0,1)
```

二番目の例では、a|a|a、a|aa、aa|a がいずれも 3 点です。規則が重複しても、切れ目が同じなら 1 通りと数えます。逆に、文字列が同じでも切れ目の位置が違えば別の分割です。

登録数を M、文字数を N とすると、辞書の検索を平均定数時間とみなして計算時間は O(N+M) です。各部分の長さが最大 2 なので、スライスのコピーも定数時間です。分割そのものを復元しない場合は、直前の二組の値だけを残せば十分です。

ただし、長さ 2 の配列を循環バッファとして使う場合は、二つ前の値を読み終えるまで上書きしてはいけません。 新たな得点と個数は同時に保存します。""",

    r"""User: Je mesure la déshydratation d'un solide sous quatre rampes de température. La loi proposée est
\[
 \frac{d\alpha}{dt}=A\exp[-E/(RT)](1-\alpha)^n.
\]
Je ne connais ni A ni n. Dans chaque essai, je relève la température et la pente locale de la courbe de conversion au passage par α = 0,50.

| β (K/min) | T (K) | dα/dT (K⁻¹) |
|---:|---:|---:|
| 5  | 400 | 0,024000 |
| 10 | 410 | 0,020774 |
| 15 | 420 | 0,023356 |
| 20 | 430 | 0,028833 |

Comment obtenir E par la méthode de Friedman ? Mon collègue a tracé le logarithme de la dernière colonne en fonction de 1/T. Son résultat est-il exploitable ?

Assistant: Il manque le facteur de chauffage. Une courbe donne la variation de la conversion **par kelvin** ; la loi cinétique demande sa variation **par minute**. Pour une rampe de pente β,
\[
 r=\frac{d\alpha}{dt}=\frac{d\alpha}{dT}\frac{dT}{dt}
  =\beta\frac{d\alpha}{dT}.
\]

À conversion fixée, on obtient une droite :
\[
 y=\ln r=\underbrace{\ln A+n\ln(1-\alpha)}_{b_\alpha}
 -\frac{E}{R}\,x,\qquad x=1/T.
\]
Les vitesses sont exprimées dans la même unité avant de prendre leur logarithme. Les quatre valeurs de r sont 0,12000 ; 0,20774 ; 0,35034 et 0,57666 min⁻¹. Avec les deux points extrêmes, on peut déjà contrôler le signe et l'ordre de grandeur :
\[
 \frac{\ln(0{,}57666/0{,}12000)}{1/430-1/400}
 \simeq -9\,000\ \mathrm K.
\]

Pour utiliser les quatre essais :

```python
import numpy as np
T = np.array([400., 410., 420., 430.])
beta = np.array([5., 10., 15., 20.])
s = np.array([.024, .020774, .023356, .028833])
m, b = np.polyfit(1/T, np.log(beta*s), 1)
print(round(-8.3144626*m/1000, 2))  # kJ/mol
```

On trouve **74,83 kJ/mol** environ. Diviser toutes les vitesses par 60 pour passer à la seconde ne modifie que l'ordonnée à l'origine. Omettre β, en revanche, retranche à chaque point une quantité différente, corrélée à la température. La pente est donc biaisée.

**Peut-on en déduire n ?** À cette seule conversion, une infinité de couples (A,n) produisent la même valeur de \(A\,2^{-n}\). Il faudrait répéter la régression à plusieurs conversions. Si les droites sont parallèles et si le modèle reste valable, leurs ordonnées à l'origine vérifient
\[
 b_{\alpha_2}-b_{\alpha_1}
 = n\ln\frac{1-\alpha_2}{1-\alpha_1}.
\]

En pratique, chaque dérivée doit être estimée sur la courbe de son propre essai, par exemple par un ajustement polynomial local autour du passage à 50 %. La différence entre deux lignes du tableau compare deux rampes, pas deux instants d'une même expérience. Elle ne fournit donc pas la dérivée cherchée.

Si les pentes diffèrent nettement, on rapportera plutôt une énergie apparente en fonction de la conversion. Avant d'invoquer une nouvelle étape, il faut vérifier la sensibilité du résultat au lissage, au retard thermique et au choix de la ligne de base. Quatre points presque alignés ne suffisent pas à identifier un mécanisme. On peut répéter indépendamment chaque rampe pour quantifier la dispersion entre essais.""",

    r"""User: 真空中两个点电荷 +2q 和 −q 分别固定在 (0,0)、(d,0)，其中 q,d>0。将第三个电荷 +q 从无穷远缓慢移到 P=(d/2,d/2)，再沿垂直平分线移向中点 M。有人说：“两边距离相等，水平分力抵消；系统总势能为负，外力做负功。”两句都对吗？求 P 处总势能、第三个电荷所受的力，并找出运动途中总势能为零的位置。

Assistant: <think>
The pair already present has energy −2kq²/d. This term belongs in the total but cancels from the work of inserting a third charge. On the bisector, the potential reduces to that of a single net charge at the common distance. That reduction holds only on the line. Differentiation along it gives the vertical force, not the horizontal component. Resolve the vectors before imposing symmetry.
</think>

两句都不对。以下取无限远为电势零点，不计点电荷的自能，令 k=1/(4πε₀)。

**一、先分清两个量**

记第三个电荷在 (d/2,y) 时到两端的距离为 r。三对相互作用各算一次：

\[
 U(y)=kq^2\left(-\frac{2}{d}+\frac{2}{r}-\frac1r\right),
 \qquad r=\sqrt{d^2/4+y^2}.
\]

在 P 处，r=d/√2，故总势能为 (√2−2)kq²/d，确实为负。但在引入第三个电荷之前，原有电荷对的势能更低。准静态搬运时动能不变，支架不移动，外力做功为
\[
 W_{\infty\to P}=U(P)-U(\infty)=\sqrt2\,kq^2/d>0.
\]

**二、分力不能只看距离**

左侧正电荷排斥第三个电荷，方向向右上；右侧负电荷吸引它，方向向右下。用 kq²/d² 作力的单位，两项分别为
\[
 \mathbf F_1=4(1,1)/\sqrt2,\qquad
 \mathbf F_2=2(1,-1)/\sqrt2.
\]
所以实际合力是 \(\mathbf F=(3\sqrt2,\sqrt2)kq^2/d^2\)。水平分量相加，竖直分量才是相减。

**三、到中点会发生什么？**

令 U=0，得到 r=d/2，即 y=0。故从 P 走到 M 的途中没有别的零点，恰在终点总势能才为零。第二段外力做功为 (2−√2)kq²/d，两段合计 2kq²/d。

势能为零不意味着平衡。在 M 处，左端的排斥力和右端的吸引力均向右，合力大小为 12kq²/d²。若有光滑的竖直导轨，可以由导轨承担水平反力；这个反力垂直于位移，不做功。

还可用微分复核：在垂直平分线上，
\[
 -\frac{dU}{dy}=\frac{kq^2y}{(d^2/4+y^2)^{3/2}}.
\]
代入 y=d/2 得到的正是上面的竖直分量。先把横坐标固定再求导，会丢掉横向变化的信息，不能据此断言水平力为零。

若只问“第三个电荷的势能”，则不应加上两个固定电荷之间的相互作用项。此时 P 和 M 两处的值都为正，零点在无限远处。 参考零点相同，比较的却是两个不同的物理量。""",

    r"""User: アト秒パルスの発生法として、高次高調波発生（HHG）とチャープパルス増幅（CPA）を混同しています。波長 800 nm のレーザーで気体を照射し、奇数次の高調波が第 21 次から第 35 次まで観測されました。このスペクトルから、孤立した 100 as の光パルスが得られたと判断できますか。時間とエネルギーの両方から説明してください。

Assistant: **発生機構は HHG ですが、強度スペクトルだけでは孤立パルスとは判定できません。**

CPA は短い光パルスを時間的に引き伸ばし、ピーク強度を下げてから増幅し、最後に圧縮する技術です。強い駆動光を用意する役割を担います。一方、気体中の HHG では、強い電場で原子から離れた電子が電場の反転によって戻り、再結合するときに光を放ちます。戻る時刻によって運動エネルギーが違うため、広い範囲の光子エネルギーが現れます。

### 1. 時間間隔

基本波の周期は
\[
 T=\lambda/c\simeq 2.67\ \mathrm{fs}.
\]
隣り合う奇数次の角周波数差は 2ω です。電場の正周波数成分を
\[
 E(t)=\sum_{j=0}^{7}a_j
 \exp\{i[(21+2j)\omega t+\phi_j]\}
\]
と書くと、半周期後には各項の符号が一斉に反転します。したがって E(t+T/2)=−E(t) で、強度は約 1.33 fs ごとに繰り返します。位相がそろっても、理想的な離散線だけなら得られるのはパルス列です。

### 2. 帯域幅

基本波の光子エネルギーは hc/λ ≈ 1.55 eV です。両端の差は (35−21)×1.55 ≈ 21.7 eV。ガウス形の強度分布を仮定し、仮にこれを半値全幅とみなすと、フーリエ限界の目安は
\[
 \Delta t=0.441h/\Delta E
 \simeq 0.084\ \mathrm{fs}=84\ \mathrm{as}.
\]
これは 100 as という桁が不自然でないことを示すだけです。端から端までの幅は半値全幅とは限らず、離散的なスペクトルにガウス形の式をそのまま適用することもできません。

### 3. 何を測ればよいか

例えば全成分の位相に周波数の一次式を加えると、波形は時間方向に移動するだけです。二次の項を加えると、周波数によって群遅延が変わり、ピークが広がったり分裂したりします。どちらもスペクトル強度は同じです。

孤立させるには、短い駆動パルスや偏光ゲートを使い、発光する時間帯を一つの半周期に絞ります。その上で、遅延を変えながら光電子の運動エネルギー分布を測るアト秒ストリーキングなどにより、時間波形を再構成します。主ピークの半値全幅に加えて、前後の副ピークと主ピークの強度比も報告すれば、短さと孤立の度合いを区別できます。

なお、1 fs = 1000 as なので、隣のピークまでの間隔は約 1330 as です。100 as という値が個々のピーク幅を表すのか、列全体の長さを表すのかも確認してください。 パルス幅と繰り返し周期を混同すると、約 13 倍の差が生じます。""",
)


# Adapted from NVIDIA Corporation, Nemotron-SFT-Multilingual-v2, CC BY 4.0 rows only.
# https://huggingface.co/datasets/nvidia/Nemotron-SFT-Multilingual-v2
# https://creativecommons.org/licenses/by/4.0/
# Rewritten questions, solutions and checks in Hindi, Japanese, Korean and Brazilian Portuguese.
NEMOTRON_V2 = (
    r"""User: सूची a में n पूर्णांक हैं। स्थान i पर खड़ी संख्या के लिए L उन संख्याओं की गिनती है जो उससे बाईं ओर हैं और उससे बड़ी हैं। R उन संख्याओं की गिनती है जो दाईं ओर हैं और उससे छोटी हैं। |R−L| का न्यूनतम मान और वह पहला स्थान बताइए जहाँ यह मान मिलता है। स्थानों की गिनती शून्य से शुरू होती है।

पहले संस्करण में सभी संख्याएँ अलग थीं। ऋणात्मक मान और एक ही संख्या की कई प्रतियाँ भी हो सकती हैं। बराबर को न बड़ा मानना है न छोटा। n दस लाख तक हो सकता है। क्या दो अलग-अलग दिशाओं से गिनती करने के बजाय एक बार छाँटने से काम चलेगा? पायथन में हल दीजिए।

Assistant: <think>
स्थिर क्रम में बराबर मानों का आपसी क्रम नहीं बदलता। मूल सूची में किसी तत्व के पहले जितने छोटे या बराबर तत्व थे, वे छँटी हुई सूची में भी उससे पहले रहेंगे। बाईं ओर के बड़े तत्व उसके बाद चले जाएँगे और दाईं ओर के छोटे तत्व उसके पहले आ जाएँगे। इसलिए नए और पुराने स्थानों का अंतर ठीक R−L है। बराबर मानों को एक ही स्थान देना इस तर्क की शर्त तोड़ देता है।
</think>

हाँ। मानों की जगह उनके **मूल सूचकांक** छाँटिए। यदि छँटी हुई सूची में मूल सूचकांक i का स्थान j है, तो उसके लिए उत्तर का उम्मीदवार |j−i| है।

### उदाहरण

मान लें कि सूची [4, 1, 4, 3, 1] है। दोनों चौकों और दोनों इक्कों को अलग पहचानने के लिए उनके मूल स्थान साथ लिखते हैं।

```text
मूल क्रम     (4,0) (1,1) (4,2) (3,3) (1,4)
बढ़ता क्रम   (1,1) (1,4) (3,3) (4,0) (4,2)
```

| i | a[i] | L | R | j | j−i |
|--:|-----:|--:|--:|--:|----:|
| 0 | 4 | 0 | 3 | 3 | 3 |
| 1 | 1 | 1 | 0 | 0 | −1 |
| 2 | 4 | 0 | 2 | 4 | 2 |
| 3 | 3 | 2 | 1 | 2 | −1 |
| 4 | 1 | 3 | 0 | 1 | −3 |

न्यूनतम अंतर 1 है। यह स्थान 1 और 3 दोनों पर मिलता है, इसलिए उत्तर (1, 1) है।

### प्रमाण

मूल स्थान i से पहले ठीक i तत्व हैं। उनमें से L हटाने पर i−L ऐसे तत्व बचते हैं जो a[i] से छोटे या उसके बराबर हैं। स्थिर छँटाई के बाद इन सभी की गिनती j में होगी। शेष सूची से ठीक R तत्व और जुड़ेंगे। इस तरह

\[
 j = (i-L)+R,\qquad |R-L|=|j-i|.
\]

यह तर्क हर प्रति पर अलग से लागू होता है। उदाहरण के लिए [2, 2, 1] में दोनों 2 का अंतिम स्थान क्रमशः 1 और 2 है। यदि दोनों को पहला स्थान 1 दिया जाए तो दूसरे 2 का विस्थापन शून्य निकलेगा। वास्तव में उसके दाईं ओर एक छोटा तत्व है और बाईं ओर कोई बड़ा तत्व नहीं है।

### कार्यान्वयन

```python
def closest(a):
    n = len(a)
    if n == 0:
        raise ValueError("सूची खाली है")
    order = sorted(range(n), key=a.__getitem__)
    return min((abs(j-i), i) for j, i in enumerate(order))

assert closest([4, 1, 4, 3, 1]) == (1, 1)
assert closest([2, 2, 1]) == (1, 0)
assert closest([-7]) == (0, 0)
assert closest([9, 9, 9]) == (0, 0)
```

पायथन की छँटाई स्थिर है। range से सूचकांक पहले ही बढ़ते क्रम में मिलते हैं, इसलिए कुंजी में केवल मान रखना पर्याप्त है। min पहले अंतर की तुलना करता है और बराबरी पर मूल सूचकांक की। समय O(n log n) और अतिरिक्त स्थान O(n) है।""",

    r"""User: n×n の白黒画像に、一辺 k の正方形の消しゴムをちょうど一度だけ使います。正方形の中はすべて白になります。黒い画素が一つもない行と列の合計を最大化してください。同点なら左上の座標が辞書順で最小のものを選びます。入力は n, k と、B が黒、W が白を表す n 行の文字列です。1 ≤ k ≤ n ≤ 2000。座標は 1 始まりです。

行ごとに黒い部分の両端を調べるところまではできました。ただ、すべての置き場所で行と列を調べ直すと間に合いません。小さな例で添字を確認してから、C++17 で実装してください。

Assistant: <think>
消しゴムが覆う画素の集合と、ある行を白くできる置き場所の集合は別のものです。後者を左上座標の平面に描くと長方形になります。各行と各列は、この平面上の長方形一つに 1 点を加えるだけです。初めから白い線はどこに置いても残るので定数項として数えます。長方形を二次元差分で記録すれば、各点での合計は最後に一度だけ復元できます。
</think>

### 置き場所を表す盤面

実装では座標を 0 始まりにします。左上を (x,y) とすると、行方向には x から x+k−1、列方向には y から y+k−1 までを消せます。左上の候補は各方向に m=n−k+1 個です。

行 r の黒画素の最左列を L、最右列を R とします。途中に白い画素があっても、両端を含めばその間も消えます。必要十分条件は

\[
 x\le r\le x+k-1,\quad y\le L,\quad R\le y+k-1.
\]

左上の座標について解くと
\[
 r-k+1\le x\le r,\qquad R-k+1\le y\le L.
\]
それぞれを [0,m−1] と交差させます。R−L+1 が k を超えると、二つ目の区間は空になります。列 c の最上行が U、最下行が D のときも同様で、区間は [D−k+1,U] と [c−k+1,c] です。

### 手計算

```text
4 2
WBBW
WWBW
WWWW
BWWW
```

行 0 は x=0, y=1 のときだけ白くなります。行 1 は x が 0 または 1、y が 1 または 2 なら白くなります。行 2 と列 3 はすでに白いので基礎点は 2 です。

左上を (0,1) にすると、行 0、行 1、列 1、列 2 の四本が新たに白くなります。左下の黒画素だけが残り、行 3 と列 0 は白くなりません。出力は得点、行、列の順に `6 1 2` です。

### 実装

長方形の両端を含めて更新します。右端の次と下端の次に負の印を置き、二重に引いた右下を戻します。末尾の番兵を含めて配列は (m+1)×(m+1) にします。

```cpp
#include <algorithm>
#include <iostream>
#include <string>
#include <vector>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int n, k;
    if (!(cin >> n >> k)) return 0;
    int m = n - k + 1, base = 0;
    vector<vector<int>> d(m+1, vector<int>(m+1));
    vector<int> top(n, n), bottom(n, -1);

    auto add = [&](int a, int b, int c, int e) {
        a = max(a, 0); b = min(b, m-1);
        c = max(c, 0); e = min(e, m-1);
        if (a > b || c > e) return;
        ++d[a][c];     --d[a][e+1];
        --d[b+1][c];   ++d[b+1][e+1];
    };

    for (int r = 0; r < n; ++r) {
        string s;
        cin >> s;
        int l = n, h = -1;
        for (int c = 0; c < n; ++c) {
            if (s[c] != 'B') continue;
            l = min(l, c);
            h = c;
            top[c] = min(top[c], r);
            bottom[c] = r;
        }
        if (h < 0) ++base;
        else add(r-k+1, r, h-k+1, l);
    }
    for (int c = 0; c < n; ++c) {
        if (bottom[c] < 0) ++base;
        else add(bottom[c]-k+1, top[c], c-k+1, c);
    }

    int best = -1, row = 0, col = 0;
    for (int x = 0; x < m; ++x) {
        int run = 0;
        for (int y = 0; y < m; ++y) {
            run += d[x][y];
            d[x][y] = run + (x ? d[x-1][y] : 0);
            int score = base + d[x][y];
            if (score > best) {
                best = score;
                row = x; col = y;
            }
        }
    }
    cout << best << ' ' << row+1 << ' ' << col+1 << '\n';
}
```

横方向の差分を run に累積し、復元済みの一行上を加算しています。走査順が辞書順なので、同点では答えを更新しません。入力を一行ずつ処理できるため、元画像を保存する必要はありません。時間計算量は O(n²+m²)、補助記憶量は O(n+m²) です。

User: 消しゴムの面積が同じなら、黒い画素を最も多く消せる場所を選ぶ方法でもよいですか。

Assistant: 次の画像で k=2 としてみてください。

```text
BBWWB
BBWWB
WWBWW
WWWWW
BBWWW
```

左上の 2×2 は黒を四つ消せます。しかし最初の二行には右端にも黒があり、最初の二列には最下行にも黒があります。したがって新たに白くなる線は一本もありません。一方、中央の黒を一つ消せば、その行と列が同時に白くなります。画素数の最大化では、この差を扱えません。

テストでは次の境界も確認できます。

- k=n なら全画素が消え、答えは必ず 2n 点、座標は (1,1) です。
- 全面が白なら基礎点だけで 2n 点になり、差分配列はすべて 0 のままです。
- 全面が黒で k<n ならどの線にも黒が残ります。最大値が 0 のときにも座標を確定できるよう、初期値を −1 にしています。

差分の符号を調べるときは、得点の最大値だけでなく、全候補の得点表を直接計算したものと比較すると便利です。右端の処理を一列間違えても、最大値だけは変わらない場合があります。小さな盤面なら全パターンを試せます。例えば 3×3 の場合は全部で 512 通りです。""",

    r"""User: 결정 구조를 정밀화하는 프로그램에서 복소 구조 인자 F를 갱신하려고 합니다. 회절 실험으로는 진폭 A만 측정했고 위상은 모릅니다. 실공간에서는 용매 영역의 전자 밀도가 0에 가깝다는 정보를 이용합니다. 작은 격자에서는 잘 맞는데 격자 크기를 바꾸면 같은 학습률에서 발산합니다.

격자점 수를 N, 용매 영역에서만 1인 마스크를 M이라 하고, U를 유니터리 이산 푸리에 변환으로 두겠습니다. 밀도는 ρ=U*F이고 별표는 켤레 전치를 뜻합니다. 최소화할 목적 함수는 다음과 같습니다.

\[
 J(F)=\frac12\sum_h\frac{(|F_h|-A_h)^2}{\sigma_h^2}
 +\frac{1}{2\tau^2}\sum_j M_j|\rho_j|^2.
\]

실수부와 허수부를 별도 변수로 볼 때 기울기를 구해 주세요. 켤레 대칭을 강제하면 계수가 왜 달라지는지, 수치 미분으로 어디까지 검증할 수 있는지도 궁금합니다.

Assistant: <think>
복소 공간을 실수 벡터 공간으로 보고 내적을 Re⟨x,y⟩로 정하면 두 성분의 미분을 복소수 하나로 묶을 수 있다. 진폭 항은 각 주파수에서 반지름 방향으로만 작용한다. 밀도 항은 역변환으로 실공간에 간 뒤 마스크를 적용하고 그 역변환의 수반 연산으로 돌아와야 한다. 정규화를 바꾸면 역연산과 수반 연산이 달라진다. 대칭인 두 계수를 독립 변수 하나로 저장할 때에는 두 계수의 변화가 모두 미분에 들어간다.
</think>

### 1. 무엇을 기울기라고 부르는가

\(F_h=x_h+i y_h\)라 쓰고 다음 규약을 사용하겠습니다.

\[
 g_h=\frac{\partial J}{\partial x_h}
      +i\frac{\partial J}{\partial y_h},
 \qquad dJ=\operatorname{Re}\sum_h\overline{g_h}\,dF_h.
\]

이 정의에서 경사 하강은 F ← F−ηg입니다. 위르팅거 미분으로 쓴 \(\partial J/\partial\overline F\)는 이 g의 절반입니다. 문헌과 코드에 나타나는 2의 차이를 비교할 때 먼저 이 규약을 확인해야 합니다.

### 2. 진폭 오차와 밀도 오차

\(r_h=\sqrt{x_h^2+y_h^2}>0\)이면
\[
 dr_h=\frac{x_h\,dx_h+y_h\,dy_h}{r_h}.
\]
따라서 진폭 항의 기울기는
\[
 g_h^{(A)}=\frac{r_h-A_h}{\sigma_h^2}\frac{F_h}{r_h}.
\]
현재 위상을 유지하면서 진폭만 바꾸는 방향입니다. 반대로 순수한 위상 변화 \(dF_h=iF_h\,d\theta\)를 대입하면 이 항의 일차 변화는 0입니다.

밀도 항은 \(d\rho=U^*dF\)를 이용하면
\[
 dJ_\rho=\frac{1}{\tau^2}
 \operatorname{Re}\langle M\rho,U^*dF\rangle
 =\frac{1}{\tau^2}
 \operatorname{Re}\langle U(M\rho),dF\rangle.
\]
여기서 Mρ는 각 격자점에서의 곱입니다. 최종적으로
\[
 \boxed{g=g^{(A)}+U(M\rho)/\tau^2}.
\]
실수부와 허수부가 각각 요청한 두 편미분입니다. 용매 밖의 밀도를 지우는 작업은 기울기 계산 중에만 합니다. 원래의 밀도 배열을 덮어쓰면 다음 단계의 진단에 잘못된 값이 들어갈 수 있습니다.

### 3. 작은 격자에서 검산

```python
import numpy as np

def value_grad(F, A, sigma, M, tau):
    r = np.abs(F)
    if np.any((r == 0) & (A != 0)):
        raise ValueError("진폭이 0인 점에서 미분 불가")
    phase = np.divide(F, r, out=np.zeros_like(F), where=r > 0)
    rho = np.fft.ifftn(F, norm="ortho")
    val = .5 * np.sum(((r-A)/sigma)**2)
    val += .5 * np.sum(M * abs(rho)**2) / tau**2
    g = (r-A) * phase / sigma**2
    g += np.fft.fftn(M*rho, norm="ortho") / tau**2
    return val, g

rng = np.random.default_rng(17)
def sample():
    return rng.normal(size=(5,6)) + 1j*rng.normal(size=(5,6))

F, H = sample(), sample()
H /= np.linalg.norm(H)
A = abs(sample())
M = rng.random(F.shape) < .4
args = (A, .8, M, 1.3)
_, g = value_grad(F, *args)
eps = 1e-5
jp = value_grad(F+eps*H, *args)[0]
jm = value_grad(F-eps*H, *args)[0]
np.testing.assert_allclose((jp-jm)/(2*eps),
                           np.vdot(g, H).real, atol=1e-8)
```

이 검사는 복소 배열 전체를 자유롭게 움직일 때의 방향 미분을 확인합니다. 실수 밀도를 나타내는 매개변수의 기울기까지 자동으로 검사하지는 않습니다.

### 4. 켤레 대칭과 정규화

실수 밀도라면 \(F_{-h}=\overline{F_h}\)입니다. 한 쌍을 z와 그 켤레로 저장하면 자유 변수 z에 대한 기울기는
\[
 g_z=g_h+\overline{g_{-h}}.
\]
대칭인 경우에는 2g_h가 됩니다. 영주파수처럼 자기 자신과 짝을 이루는 위치는 실수 변수 하나이므로 실수부만 취하고 두 배로 만들지 않습니다. 반쪽만 저장할 때 목적 함수에서 이미 중복을 제거했다면 가중치부터 다시 확인해야 합니다.

기본 설정의 NumPy 역변환은 정방향 변환의 켤레 전치를 N으로 나눕니다. 이때 역변환의 수반은 정방향 변환을 N으로 나눈 것입니다. 정방향 변환만 호출하면 밀도 항의 기울기가 N배 커집니다. 먼저 M을 모두 1로 놓고 유니터리 규약에서 밀도 기울기가 F/τ²인지 확인하세요.

### 5. 원점에서의 예외

A가 양수인데 F가 0이면 진폭 항은 원점에 뾰족한 부분이 있습니다. 실수축을 따라 양쪽에서 접근하면 기울기의 부호가 달라집니다. 이때 중앙 차분이 0이라고 해서 미분이 존재하는 것은 아닙니다. 영점 부근의 수치 검사가 필요하면 진폭을 \(\sqrt{|F|^2+\varepsilon^2}\)로 바꾼 목적 함수와 그에 맞는 기울기를 함께 검사하세요. 분모에만 작은 값을 더하면 원래 목적 함수의 정확한 미분도, 위에서 정의한 완화 함수의 미분도 아닙니다. 작은 격자에서는 실수 방향과 순허수 방향을 각각 검사하면 켤레를 잘못 취한 위치를 찾기 쉽습니다. 이때는 특히 허수부의 부호를 확인하세요.""",

    r"""User: Em um detector óptico o pico ideal é descrito por
\[
 I(t)=b+A\exp\left[-\frac{(t-t_0)^2}{2\sigma^2}\right].
\]
O sistema exporta só os horários em que o sinal cruza cada limiar, um na subida e outro na descida. A linha de base vale 12 mV. Tenho estes dados de um único pulso:

| Limiar absoluto (mV) | Subida (ms) | Descida (ms) |
|---:|---:|---:|
| 92 | 8,000 | 12,000 |
| 22 | 6,000 | 14,000 |

Dá para recuperar a largura à meia altura, a amplitude e a área sem conhecer o valor no máximo? Um colega mediu a largura a 92 mV em outro lote e concluiu que o detector ficou mais lento porque o pulso apareceu mais largo. Como testar essa conclusão sem confundir ganho e duração? Quero também um critério para rejeitar leituras incompatíveis com o modelo.

Assistant: <think>
A altura relevante é a diferença entre o limiar e a linha de base. Os dois cruzamentos têm o mesmo afastamento em relação ao centro. Ao elevar a largura ao quadrado, a dependência do logaritmo da amplitude vira um termo aditivo, que desaparece na diferença entre os dois níveis. Isso permite estimar a escala temporal sem medir o topo do pico. A média dos cruzamentos oferece uma verificação de simetria independente da largura. Já dois níveis, sozinhos, não permitem testar a linearidade da relação entre largura ao quadrado e logaritmo da altura.
</think>

O pico tem **amplitude de 160 mV acima da linha de base**, centro em **10 ms** e largura à meia altura de **4 ms**. A tensão máxima prevista é 172 mV. Neste exemplo o limiar de 92 mV coincide com a meia altura; essa coincidência precisa ser demonstrada antes de usar a mesma referência em outro lote.

### 1. Das marcas de tempo aos parâmetros

Seja H o limiar absoluto e h=H−b a altura líquida. Há dois cruzamentos distintos quando 0<h<A. A equação do detector fornece

\[
 t_\pm=t_0\pm\sigma\sqrt{2\ln(A/h)}.
\]

É útil guardar duas combinações dos horários medidos:
\[
 c=\frac{t_++t_-}{2},\qquad W=t_+-t_-.
\]
O modelo prevê c constante e
\[
 W^2=8\sigma^2\ln(A/h).
\]

Nos dois registros, c=10 ms. O nível alto corresponde a h₁=80 mV e W₁=4 ms; o baixo, a h₂=10 mV e W₂=8 ms. Subtraindo as equações na ordem que deixa o numerador positivo,

\[
 \sigma^2=\frac{W_2^2-W_1^2}{8\ln(h_1/h_2)}
 =\frac{64-16}{8\ln 8}
 =\frac{2}{\ln 2}\ \mathrm{ms}^2.
\]

Logo, σ ≈ 1,699 ms. Para achar a amplitude, basta voltar a uma das equações:
\[
 A=h_1\exp\left(\frac{W_1^2}{8\sigma^2}\right)
 =80\exp(\ln 2)=160\ \mathrm{mV}.
\]
A segunda leitura dá 10 exp(4 ln 2)=160 mV, o mesmo valor. Essa última igualdade é uma conferência de aritmética, não uma validação independente: as duas leituras entraram no ajuste.

### 2. Largura e área

À meia altura líquida, o limiar absoluto é b+A/2 e a largura vale
\[
 W_{1/2}=2\sqrt{2\ln 2}\,\sigma=4\ \mathrm{ms}.
\]
Metade da tensão máxima seria 86 mV. Esse nível estaria abaixo do correto e produziria uma largura maior.

A área do pulso, descontado o fundo, é a integral da gaussiana:
\[
 S=\int_{-\infty}^{\infty}[I(t)-b]\,dt
 =A\sigma\sqrt{2\pi}
 =320\sqrt{\pi/\ln 2}\ \mathrm{mV\,ms}.
\]
Isso dá aproximadamente 681,3 mV·ms. Integrar o sinal bruto em uma janela de duração T acrescentaria bT e ainda deixaria de fora as caudas além da janela.

### 3. Um contraexemplo para a interpretação do lote

Suponha que o ganho dobre a amplitude líquida, de 160 para 320 mV, mantendo a linha de base e σ. No limiar fixo de 92 mV, a nova largura é
\[
 W'=\sqrt{8\sigma^2\ln(320/80)}
 =4\sqrt2\ \mathrm{ms}.
\]
A leitura aumenta cerca de 41%, embora a escala temporal seja idêntica. Para comparar os lotes, recalcule σ com dois ou mais limiares em cada pulso, ou use uma fração fixa da amplitude líquida se houver uma medida confiável do máximo. A largura observada também inclui a duração do estímulo; para atribuir uma mudança ao detector, mantenha o estímulo sob controle.

### 4. Implementação e verificação

```python
from math import exp, log, sqrt, pi, isclose

def pico(base, alto, baixo):
    h1, a1, z1 = alto
    h2, a2, z2 = baixo
    if not (h1 > h2 > base and a2 < a1 < z1 < z2):
        raise ValueError("cruzamentos fora de ordem")
    w1, w2 = z1-a1, z2-a2
    s2 = (w2-w1)*(w2+w1)/(8*log((h1-base)/(h2-base)))
    amp = (h1-base)*exp(w1*w1/(8*s2))
    return {
        "sigma": sqrt(s2),
        "amplitude": amp,
        "largura": sqrt(8*log(2)*s2),
        "area": amp*sqrt(2*pi*s2),
        "desvio_centro": (a1+z1-a2-z2)/2,
    }

p = pico(12, (92, 8, 12), (22, 6, 14))
assert isclose(p["largura"], 4)
assert isclose(p["amplitude"], 160)
assert p["desvio_centro"] == 0
```

Para um terceiro limiar, por exemplo 52 mV, a altura líquida é 40 mV. A previsão é W²=32 ms² e os cruzamentos devem ocorrer em 10 ± 2√2 ms. Uma medida adicional permite comparar esses valores com os observados sem reutilizar o terceiro ponto no ajuste.

Se cada horário tiver erro independente, com desvio padrão u, o desvio padrão de cada centro será u/√2 e o da diferença entre os centros será u. Uma regra de triagem é sinalizar pulsos para os quais o módulo dessa diferença exceda 3u. Com u=0,020 ms, o limite é 0,060 ms. Essa regra testa simetria; um pulso simétrico não gaussiano pode passar por ela.

Com vários níveis, faça o gráfico de W² contra ln(h/h₀), usando uma altura de referência h₀ na mesma unidade. A inclinação esperada é −8σ². Procure curvatura sistemática nos resíduos e repita o ajuste variando a linha de base dentro da incerteza medida. Um erro comum em b afeta todos os níveis de forma correlacionada, sobretudo os mais baixos. Se o fundo for desconhecido, as duas larguras não bastam para estimar simultaneamente b, A e σ. Meça o fundo antes do pulso, em uma janela de referência sem sinal residual.""",
)


# Original standalone texts. Lengths include BOS and are checked against the World vocabulary.
PRETRAIN = (
    # Source and configuration
    (r"""import { useEffect, useRef, useState } from "react";

export function useSearch(term, delay = 180) {
  const [result, setResult] = useState({ state: "idle", hits: [] });
  const generation = useRef(0);

  useEffect(() => {
    const id = ++generation.current;
    const query = term.trim();
    if (!query) {
      setResult({ state: "idle", hits: [] });
      return;
    }

    // Keep the previous results visible until the new request completes.
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      setResult(old => ({ ...old, state: "loading" }));
      try {
        const params = new URLSearchParams({ q: query, limit: "20" });
        const res = await fetch("/search?" + params, {
          signal: controller.signal,
          headers: { Accept: "application/json" },
        });
        if (!res.ok) throw new Error(`Search failed (HTTP ${res.status})`);
        const { hits } = await res.json();
        if (!Array.isArray(hits)) throw new TypeError("Expected a hits array");
        if (id === generation.current) setResult({ state: "ready", hits });
      } catch (error) {
        if (!controller.signal.aborted && id === generation.current) {
          setResult(old => ({
            ...old, state: "error", message: String(error),
          }));
        }
      }
    }, delay);

    return () => {
      ++generation.current;
      clearTimeout(timer);
      controller.abort();
    };
  }, [term, delay]);

  return result;
}""", 378),

    (r"""type Frame<T> =
  | { kind: 'reset'; items: readonly T[] }
  | { kind: 'upsert'; item: T }
  | { kind: 'remove'; key: string };

export function reduceFrame<T extends { id: string }>(
  before: ReadonlyMap<string, T>,
  frame: Frame<T>,
): ReadonlyMap<string, T> {
  switch (frame.kind) {
    case 'reset':
      return new Map(frame.items.map(row => [row.id, row] as const));
    case 'upsert': {
      const { id } = frame.item;
      if (Object.is(before.get(id), frame.item)) return before;
      return new Map(before).set(id, frame.item);
    }
    case 'remove': {
      if (!before.has(frame.key)) return before;
      const after = new Map(before);
      after.delete(frame.key);
      return after;
    }
    default: {
      const unexpected: never = frame;
      throw new TypeError(JSON.stringify(unexpected));
    }
  }
}

// A change in referential identity invalidates cached selectors.
const rows = new Map([['a', { id: 'a', price: 0 }]]);
const next = reduceFrame(rows, { kind: 'remove', key: 'b' });
console.assert(next === rows);
const empty = reduceFrame(rows, { kind: 'reset', items: [] });
console.assert(empty.size === 0 && rows.size === 1);

const item = rows.get('a')!;
console.assert(reduceFrame(rows, { kind: 'upsert', item }) === rows);
const updated = reduceFrame(rows, {
  kind: 'upsert', item: { ...item, price: 12 },
});
console.assert(updated.get('a')?.price === 12 && item.price === 0);""", 441),

    (r"""<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Catalogue des estampes</title>
  <style>
    :root { color-scheme: light dark; }
    body { margin: 2rem auto; width: min(92%, 68rem); }
    form { display: flex; gap: .5rem; flex-wrap: wrap; }
    input { min-width: 0; flex: 1 1 18rem; }
    button, input { font: inherit; padding: .6em .8em; }
    :focus-visible { outline: 3px solid currentColor; outline-offset: 3px; }
    @media print {
      form, nav { display: none; }
      a[href^="https:"]::after { content: " (" attr(href) ")"; }
    }
  </style>
</head>
<body>
  <main>
    <h1>Estampes du XIX<sup>e</sup> siècle</h1>
    <form action="/catalogue" method="get" role="search">
      <label for="q">Auteur ou titre</label>
      <input type="search" id="q" name="q" value="L&#39;atelier">
      <button>Rechercher</button>
    </form>
    <p role="status">2 résultats sur 187 notices.</p>
    <ol>
      <li><a href="/n/84">L'atelier du graveur</a>, 1843</li>
      <li><a href="/n/92">À la porte de l'atelier</a>, vers 1850</li>
    </ol>
  </main>
</body>
</html>""", 409),

    (r"""#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

struct span {
    const uint8_t *data;
    size_t size;
};

/* The first two bytes are the payload length in network order.
 * Input and output are distinct objects. The payload is borrowed;
 * the caller retains ownership of the original storage. */
static bool next_record(struct span *in, struct span *payload)
{
    if (in->size < 2)
        return false;

    const uint8_t *p = in->data;
    size_t len = ((size_t)p[0] << 8) | p[1];
    if (len > in->size - 2)
        return false;

    payload->data = p + 2;
    payload->size = len;
    in->data += 2 + len;
    in->size -= 2 + len;
    return true;
}

#ifdef TEST
#include <assert.h>

int main(void)
{
    static const uint8_t raw[] = {0, 1, 'x', 0, 0, 0, 2, 'y'};
    struct span s = {raw, sizeof raw}, v = {0};
    assert(next_record(&s, &v) && v.size == 1 && *v.data == 'x');
    assert(next_record(&s, &v) && v.size == 0);
    const uint8_t *mark = s.data;
    assert(!next_record(&s, &v));
    assert(s.data == mark && s.size == 3);
    return 0;
}
#endif""", 372),

    (r"""#include <algorithm>
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace timeline {
using interval = std::pair<std::int64_t, std::int64_t>;

// 半开区间；相接的两段合并，不计算零长度片段。
std::vector<interval> normalize(std::vector<interval> items) {
    std::sort(items.begin(), items.end());
    std::size_t end = 0;
    for (const auto [left, right] : items) {
        if (left > right)
            throw std::invalid_argument("inverted time range");
        if (left == right) continue;
        if (end && items[end - 1].second >= left) {
            auto& last = items[end - 1];
            last.second = std::max(last.second, right);
        } else {
            items[end++] = {left, right};
        }
    }
    items.resize(end);
    return items;
}
} // namespace timeline

int main() {
    using namespace timeline;
    const std::vector<interval> input{
        {8, 10}, {-4, -1}, {2, 6}, {5, 8}, {2, 3}, {11, 11}
    };
    const std::vector<interval> expected{{-4, -1}, {2, 10}};
    assert(normalize(input) == expected);
    assert(normalize(expected) == expected);
    assert(normalize({}).empty());
    // Avoid comparing endpoints by subtraction: the range can exceed INT64_MAX.
    assert(normalize({{0, INT64_MAX}, {INT64_MIN, 0}}) ==
           (std::vector<interval>{{INT64_MIN, INT64_MAX}}));
    try {
        normalize({{5, 3}});
        assert(false && "inverted range accepted");
    } catch (const std::invalid_argument&) {
        // Invalid input, not an empty interval.
    }
}""", 465),

    (r"""package archive;

import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.stream.Collectors;
import java.util.stream.Stream;

public final class Inventory {
    public record Scan(String shelf, String code, Instant time, long serial) {}

    private static Scan newer(Scan a, Scan b) {
        int cmp = a.time().compareTo(b.time());
        if (cmp != 0) return cmp > 0 ? a : b;
        return a.serial() >= b.serial() ? a : b;
    }

    /**
     * Each barcode labels one physical copy. Keep the last observation,
     * not the first nonempty shelf encountered in the import file.
     * A blank shelf means the copy was checked out. Filtering before
     * deduplication would resurrect its previous location. The scanner
     * issues unique, increasing serials to break ties within one tick.
     */
    public static Map<String, List<String>> byShelf(Stream<Scan> scans) {
        var latest = scans.collect(Collectors.toMap(
            Scan::code, s -> s, Inventory::newer
        ));
        return latest.values().stream()
            .filter(s -> !s.shelf().isBlank())
            .collect(Collectors.groupingBy(
                Scan::shelf, TreeMap::new,
                Collectors.mapping(Scan::code,
                    Collectors.collectingAndThen(Collectors.toList(),
                        codes -> codes.stream().sorted().toList()))
            ));
    }

    public static void main(String[] args) {
        var t = Instant.parse("2026-04-17T09:15:00Z");
        var result = byShelf(Stream.of(
            new Scan("", "A12", t, 31),
            new Scan("R2", "A12", t, 30),
            new Scan("R2", "A18", t, 32)
        ).parallel());
        assert result.equals(Map.of("R2", List.of("A18")));
    }

    private Inventory() {}
}""", 480),

    (r"""// Package window computes rolling totals over the last n samples.
package window

import "sync"

type Window struct {
	mu    sync.Mutex
	buf   []int64
	next  int
	count int
	total int64
}

func New(n int) *Window {
	if n <= 0 {
		panic("window size must be positive")
	}
	return &Window{buf: make([]int64, n)}
}

// Push returns a consistent snapshot including v.
// The caller must ensure that the sum fits in int64.
func (w *Window) Push(v int64) (sum int64, count int) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.count == len(w.buf) {
		w.total -= w.buf[w.next]
	} else {
		w.count++
	}
	w.buf[w.next] = v
	w.total += v
	w.next = (w.next + 1) % len(w.buf)
	return w.total, w.count
}

// Values returns a snapshot in chronological order. After a wrap the
// oldest sample is at next, not at the beginning of the backing array.
func (w *Window) Values() []int64 {
	w.mu.Lock()
	defer w.mu.Unlock()
	out := make([]int64, w.count)
	if w.count < len(w.buf) {
		copy(out, w.buf[:w.count])
		return out
	}
	n := copy(out, w.buf[w.next:])
	copy(out[n:], w.buf[:w.next])
	return out
}""", 380),

    (r"""use std::borrow::Cow;

/// Decode doubled quotes in the interior of a quoted field.
/// Positions in errors are byte offsets into the original UTF-8 slice.
pub fn unquote(s: &str) -> Result<Cow<'_, str>, usize> {
    if !s.contains('"') {
        return Ok(Cow::Borrowed(s));
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.char_indices();
    while let Some((i, ch)) = chars.next() {
        if ch == '"' && !matches!(chars.next(), Some((_, '"'))) {
            return Err(i);
        }
        out.push(ch);
    }
    Ok(Cow::Owned(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_copy_for_plain_text() {
        assert!(matches!(unquote("café"), Ok(Cow::Borrowed(_))));
    }

    #[test]
    fn embedded_quotes() {
        let got = unquote("rue de l'\"\"École\"\"").unwrap();
        assert_eq!(got.as_ref(), "rue de l'\"École\"");
        assert_eq!(unquote("雪\"").unwrap_err(), 3);
        assert_eq!(unquote("\"\"\"").unwrap_err(), 2);
    }
}""", 332),

    (r"""from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import csv
import io

CENT = Decimal("0.01")


@dataclass(frozen=True, slots=True)
class Item:
    sku: str
    qty: int
    unit_price: Decimal

    @property
    def subtotal(self) -> Decimal:
        return (self.qty * self.unit_price).quantize(CENT, rounding=ROUND_HALF_UP)


def read_items(lines: Iterable[str]) -> Iterator[Item]:
    reader = csv.DictReader(lines, delimiter=";")
    if reader.fieldnames != ["sku", "qty", "price"]:
        raise ValueError("unexpected columns")
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"line {reader.line_num}: expected three fields")
        sku = row["sku"].strip()
        try:
            qty = int(row["qty"])
            amount = Decimal(row["price"].replace(",", "."))
        except (ValueError, InvalidOperation) as exc:
            raise ValueError(f"line {reader.line_num}: malformed number") from exc
        # Returns carry a negative quantity, never a negative unit price.
        if not sku or not amount.is_finite() or amount < 0:
            raise ValueError(f"line {reader.line_num}: invalid SKU or price")
        yield Item(sku, qty, amount)


def test_credit_note():
    f = io.StringIO('sku;qty;price\n"A;07";3;0,335\nB;-1;0,015\n')
    items = list(read_items(f))
    assert items[0].sku == "A;07"
    assert [v.subtotal for v in items] == [Decimal("1.01"), Decimal("-0.02")]
    assert sum(v.subtotal for v in items) == Decimal("0.99")""", 458),

    (r"""-- SQLite 3: 每站每刻钟上报一次区间客流，时间戳为 UTC 区间起点。
-- 更正记录覆盖旧值。四个读数齐全才发布小时总量，缺测和零客流要区分。
WITH RECURSIVE
hours(t) AS (
    VALUES ('2026-03-01 00:00:00')
    UNION ALL
    SELECT datetime(t, '+1 hour') FROM hours
    WHERE t < '2026-03-01 23:00:00'
),
dedup AS (
    SELECT station_id, measured_at, passengers,
           row_number() OVER (
               PARTITION BY station_id, measured_at
               ORDER BY imported_at DESC, id DESC
           ) AS rn
    FROM turnstile
    WHERE measured_at >= '2026-03-01' AND measured_at < '2026-03-02'
),
totals AS (
    SELECT station_id,
           strftime('%Y-%m-%d %H:00:00', measured_at) AS t,
           count(passengers) AS samples,
           CASE WHEN count(passengers) = 4 THEN sum(passengers) END AS entries
    FROM dedup
    WHERE rn = 1
    GROUP BY station_id, t
)
SELECT s.code, h.t, coalesce(a.samples, 0) AS samples, a.entries,
       a.entries - lag(a.entries) OVER (
           PARTITION BY s.id ORDER BY h.t
       ) AS delta
FROM station AS s CROSS JOIN hours AS h
LEFT JOIN totals AS a
  ON a.station_id = s.id AND a.t = h.t
WHERE s.active = 1
ORDER BY s.code, h.t;""", 399),

    (r"""#!/usr/bin/env bash
# Print a tab-separated manifest. Members may contain spaces, but not
# literal tabs or newlines. A failed checksum must fail the entire job.
set -euo pipefail
export LC_ALL=C

usage() {
    printf 'usage: %s DIRECTORY [PATTERN]\n' "$0" >&2
    exit 64
}

(( $# == 1 || $# == 2 )) || usage
[[ -d $1 ]] || usage
pattern=${2:-'*.csv'}
cd -- "$1"
printf 'sha256\tbytes\tpath\n'

find . -type f -name "$pattern" -print0 |
    sort -z |
    while IFS= read -r -d '' file; do
        case $file in
            *$'\n'*|*$'\t'*)
                printf 'unsupported filename: %q\n' "$file" >&2
                exit 65 ;;
        esac
        # Hash via stdin so the tool never quotes the filename.
        line=$(sha256sum < "$file")
        size=$(stat -c '%s' -- "$file")
        printf '%s\t%s\t%s\n' "${line%% *}" "$size" "${file#./}"
    done""", 285),

    (r"""name: Linux package checks
on:
  pull_request:
    paths:
      - 'src/**'
      - 'tests/**'
      - 'pyproject.toml'
      - '.github/workflows/check.yml'
  workflow_dispatch:

permissions:
  contents: read

jobs:
  unit:
    runs-on: ubuntu-24.04
    timeout-minutes: 15
    strategy:
      fail-fast: false
      matrix:
        python: ['3.11', '3.12', '3.13']
    env:
      PYTHONUTF8: '1'
      TZ: Etc/UTC
    steps:
      - uses: actions/checkout@v4
        with:
          persist-credentials: false
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python }}
          cache: pip
          cache-dependency-path: pyproject.toml
      - name: Install package with test extras
        run: python -m pip install '.[test]'
      - name: Run tests outside the source directory
        working-directory: ${{ runner.temp }}
        run: |
          python -m pytest -q "$GITHUB_WORKSPACE/tests" \
            --junitxml="$RUNNER_TEMP/result.xml"
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: junit-${{ matrix.python }}
          path: ${{ runner.temp }}/result.xml
          if-no-files-found: warn""", 328),

    (r"""import { strict as assert } from 'node:assert';
import test from 'node:test';

// We handle one range only. A null result asks the caller to serve
// the complete representation, not to emit a partial response.
function parseRange(raw, size) {
  if (typeof raw !== 'string') return null;
  if (!Number.isSafeInteger(size) || size <= 0) return null;
  const m = /^bytes=(\d*)-(\d*)$/i.exec(raw.trim());
  if (!m || (!m[1] && !m[2])) return null;
  if (!m[1]) {
    const count = Number(m[2]);
    if (!Number.isSafeInteger(count) || count === 0) return null;
    return [Math.max(size - count, 0), size - 1];
  }
  const first = Number(m[1]);
  const last = m[2] ? Number(m[2]) : size - 1;
  if (!Number.isSafeInteger(last) || first >= size || first > last) {
    return null;
  }
  return [first, Math.min(last, size - 1)];
}

test('single byte range; inclusive upper bound', () => {
  assert.deepEqual(parseRange('Bytes=2-4', 8), [2, 4]);
  assert.equal(parseRange(undefined, 8), null);
  assert.equal(parseRange('bytes=0-', 0), null);
  for (const [value, expected] of [
    ['0-0', [0, 0]], ['-3', [5, 7]], ['2-', [2, 7]],
    ['-20', [0, 7]], ['6-10', [6, 7]], ['8-', null],
    ['3-1', null], ['-0', null], ['1-2,4-5', null],
  ]) {
    assert.deepEqual(parseRange('bytes=' + value, 8), expected);
  }
});""", 448),

    (r"""#' Expand an incomplete panel to all region–quarter combinations
#'
#' Blank measurements are missing, not zero. Regions with no observations
#' in a quarter are retained for the plot.
summarise_panel <- function(d) {
  stopifnot(all(c("region", "qtr", "value") %in% names(d)))
  # Unobserved levels must survive subsetting after the import.
  stopifnot(is.factor(d$region), is.factor(d$qtr), is.numeric(d$value),
            !anyNA(d$region), !anyNA(d$qtr))
  group <- interaction(d$region, d$qtr, drop = FALSE)
  idx <- split(seq_len(nrow(d)), group, drop = FALSE)
  ans <- lapply(idx, function(i) {
    x <- d$value[i]
    x <- x[is.finite(x)]
    n <- length(x)
    c(n = n, mean = if (n) mean(x) else NA_real_,
      se = if (n > 1L) sd(x) / sqrt(n) else NA_real_)
  })
  do.call(rbind, ans)
}

df <- data.frame(
  region = factor(c("Nord", "Sud", "Nord", "Est", "Nord")),
  qtr = factor(c("Q1", "Q1", "Q2", "Q1", "Q2")),
  value = c(12.4, NA, 7, 0, 9)
)
out <- summarise_panel(df)
stopifnot(nrow(out) == 6L,
          out["Nord.Q2", "mean"] == 8,
          out["Sud.Q1", "n"] == 0,
          out["Est.Q1", "n"] == 1, out["Est.Q1", "mean"] == 0,
          is.na(out["Est.Q2", "se"]))""", 448),

    # Documentation, patches and records
    (r"""## Release notes: 2.8.1 (2025-09-04)

This maintenance release fixes a regression in the path resolver. It does
not change the on-disk index format. Projects created with 2.7 can be
opened directly; projects last written by 2.6 still need a one-time
migration.

### Fixed

* Resolve relative paths against the directory containing the manifest,
  even when invoked from a nested checkout (#1841, #1846).
* Preserve the original case of a volume label when exporting a playlist.
* Skip an empty chapter at the end of a recording instead of calculating
  a negative duration. Thanks to Marta for the six-second reproducer.

### Upgrading from 2.7

1. Close all editor windows.
2. Back up `library.db` and the adjacent `covers/` directory.
3. Start the new binary with `--check-index`. This option is read-only.

| Platform | Package | Notes |
| :-- | :-- | :-- |
| Linux x86_64 | `desk-2.8.1.tar.xz` | glibc 2.31 or later |
| macOS arm64 | `Desk-2.8.1.dmg` | native build |

**Known issue:** the progress bar may stay at 99% while the last archive
is being verified. If the status line still changes, let the operation
finish before closing the window.""", 320),

    (r"""Subject: [PATCH] csv: retain a trailing empty field in the preview

The list view drops the last column when its contents are empty. This
also shifts the totals in the footer, since those use the header width.
The preview accepts unquoted, single-line records only. Keep spaces and
remove the record terminator before splitting.

Reported-by: QA desk
---
 preview.py      |  4 ++--
 test_preview.py | 10 ++++++++++
 2 files changed, 12 insertions(+), 2 deletions(-)

diff --git a/preview.py b/preview.py
--- a/preview.py
+++ b/preview.py
@@ -1,5 +1,5 @@
 def fields(line):
-    return line.strip().rstrip(",").split(",")
+    return line.removesuffix("\n").removesuffix("\r").split(",")
 # The caller uses this tuple for a missing record.
 DEFAULT_WIDTH = 1
-EMPTY = ()
+EMPTY = ("",)
diff --git a/test_preview.py b/test_preview.py
--- a/test_preview.py
+++ b/test_preview.py
@@ -1 +1,11 @@
 from preview import fields
+
+
+def test_trailing_empty():
+    assert fields("a,b,\r\n") == ["a", "b", ""]
+    assert fields(",,") == ["", "", ""]
+
+
+def test_whitespace():
+    assert fields(" a, b \n") == [" a", " b "]
+    assert fields("") == [""]""", 369),

    (r"""#417 · Export drops the first of two 02:30 readings when the clocks go back

**Environment**: desktop client 4.6.0, Linux, locale de_DE.UTF-8. The
source is an hourly meter log. The file has a UTC offset on every line.

Steps to reproduce:

1. Create an empty workspace. Set the display zone to Europe/Berlin.
2. Import the following three rows using the ISO date preset.
3. Choose File → Export → Visible interval, then open the exported CSV.

```csv
time,litres
2025-10-26T02:30:00+02:00,16
2025-10-26T02:30:00+01:00,21
2025-10-26T03:30:00+01:00,14
```

Expected three rows, total 51 litres. Actual: two rows, total 35.
The chart itself is fine. If I change the display zone to UTC before
exporting, the missing row comes back.

**Maintainer, 14:03** — Reproduced. We used the formatted local time as
a dictionary key when pivoting columns. I'll switch the key to epoch
milliseconds and leave formatting to the last pass.

**Reporter, 16:47** — Please keep the offset in the output as well.
Our importer has no way to tell which 02:30 came first without it.
I can verify a nightly build on the original 14-month file.

**Maintainer, Friday 09:12** — Fixed in 4.6.1-rc2. I added a round-trip
test that checks the imported UTC instants (00:30Z, 01:30Z, 02:30Z) as
well as the total. With the old formatter all three rows exported after
the key change, but two still collapsed on reimport.""", 413),

    (r"""openapi: 3.1.0
info:
  title: Reading Room Reservations
  version: 1.2.0
paths:
  /rooms/{roomId}/slots:
    get:
      operationId: listSlots
      parameters:
        - in: path
          name: roomId
          required: true
          schema: { type: string, pattern: '^[A-Z][0-9]{2}$' }
        - in: query
          name: date
          required: true
          description: Local calendar date at the branch.
          schema: { type: string, format: date }
        - in: query
          name: includeFull
          schema: { type: boolean, default: false }
      responses:
        '200':
          description: Slots in chronological order; no pagination.
          content:
            application/json:
              schema:
                type: array
                items:
                  $ref: '#/components/schemas/Slot'
              example:
                - startsAt: '2025-11-08T09:30:00+09:00'
                  seats: 4
                  note: null
        '404':
          description: Unknown room
components:
  schemas:
    Slot:
      type: object
      additionalProperties: false
      required: [startsAt, seats]
      properties:
        startsAt: { type: string, format: date-time }
        seats: { type: integer, minimum: 0 }
        note: { type: [string, 'null'] }""", 317),

    (r"""{
  "type": "FeatureCollection",
  "name": "pistes_cyclables",
  "bbox": [2.3104, 48.8461, 2.3178, 48.8519],
  "features": [
    {
      "type": "Feature",
      "id": "troncon-0417",
      "geometry": {
        "type": "LineString",
        "coordinates": [
          [2.3104, 48.8461],
          [2.3131, 48.8482],
          [2.3159, 48.8497],
          [2.3178, 48.8519]
        ]
      },
      "properties": {
        "sens": "double",
        "largeur_m": 2.8,
        "revetement": "enrobé",
        "ouverture": "2024-06-19",
        "comptages": {"lun": 1240, "mar": 1186, "mer": null},
        "remarque": "Accès partagé à la sortie du marché."
      }
    },
    {
      "type": "Feature",
      "id": "station-32",
      "geometry": {"type": "Point", "coordinates": [2.3131, 48.8482]},
      "properties": {
        "nom": "Jardin des Arts",
        "places": 18,
        "abri": false,
        "services": ["pompe", "eau potable"]
      }
    }
  ]
}""", 324),

    (r"""2025-04-06T01:12:54.308Z INFO  [ingest-2] opened part-0018.ndjson.gz offset=0
2025-04-06T01:12:54.490Z WARN  [ingest-2] record=118 key=units expected integer; got ""
2025-04-06T01:12:54.527Z INFO  [ingest-2] commit batch=8402 rows=999 skipped=1
2025-04-06T01:12:54.640Z ERROR [writer-1] flush failed; retry in 200 ms
Traceback (most recent call last):
  File "/srv/importer/worker.py", line 142, in flush
    sink.append(records)
  File "/srv/importer/store.py", line 88, in append
    self.db.execute("BEGIN IMMEDIATE")
sqlite3.OperationalError: database is locked
2025-04-06T01:12:54.845Z INFO  [writer-1] retry=1 acquired write lock
2025-04-06T01:12:54.861Z INFO  [writer-1] commit batch=8403 rows=1000 skipped=0
2025-04-06T01:12:55.010Z INFO  [ingest-2] checkpoint file=18 line=2000

$ sqlite3 warehouse.db 'select status, count(*) from imports group by status;'
accepted|17999
rejected|1""", 349),

    # Reporting, fiction, transcripts and community writing
    (r"""Night buses to return on two routes after factory shifts change

By Helen Ward, transport correspondent

The last bus from the east gate of Marden Works leaves at 10.48pm. For the past six months, staff on the evening shift have watched it go by while they were still putting away their tools.

From Monday, the number 16 will stop outside the gate at 11.12pm and again at 11.42pm on weekdays. The last northbound 42, due to leave the interchange at 11.58pm, will wait up to eight minutes for the second bus, the council said.

The changes follow a petition signed by 613 people. An earlier proposal to divert the airport coach was dropped after drivers pointed out that the railway bridge on Mill Lane was too low for a double-decker.

“I finish at eleven, but by the time I've changed and walked across the yard it's ten past,” said Anita Bell, who packs spare parts at the plant. “Two minutes is cutting it fine. At least now there's another one.”

The operator said it would publish passenger counts at the end of the trial in March. A return ticket will cost £4.80. Staff passes issued by the factory will be valid on the connecting bus, but not on the Saturday market shuttle.

Funding for the extra journeys comes from a levy on the neighbouring retail park. The council has not yet decided whether to renew the service beyond the spring.""", 300),

    (r"""Chapter 14. A Room with Two Doors

It was the wrong coat. I knew that before I put my hand in the pocket, although it hung on my hook and had the same miserable little burn on the cuff. Mine had a lining that caught under the arm if you reached too far. This one let me reach all the way to the hat shelf.

“Well?” Ruth called from below. “Did you find the tickets?”

I found a receipt for a bicycle repair and a small envelope with my name on it. There was no stamp. Across the flap, in a hand I had spent half my childhood trying to imitate, somebody had written Thursday, not Friday.

“Give me a minute.”

“You said that on Tuesday.”

She was right. On Tuesday I'd been standing on this very step, in my own coat then, looking for a reason not to go. I sat down. Through the banister I could see her shoes turning one at a time towards the street.

“Ruth, who came round this afternoon?”

“The man about the piano. Why?”

“And you let him upstairs?”

There was a short, deliberate silence. Then she came back into the hall, shut the front door and slid the bolt across. It was only four o'clock. The light from the narrow pane above the door fell on the stairs between us.

“He didn't come upstairs,” she said. “He came down.”""", 302),

    (r"""[录音整理] 沿江菜场的最后一个冬天（节选）

采访：你说原先这一排全是卖鱼的？

周师傅：卖鱼的在后头。你看地上，砖缝里还有一道槽，水往那边走。这一排卖豆制品，四点多钟就得来占地方，靠灯底下那俩位置最好。

采访：为什么？

周师傅：冬天太阳出来得晚呀！人家买一块豆腐，得看看边上发不发黄。那年我爸花了七块钱，扯根线，挂了个灯泡。旁边卖酱菜的老太太把坛子往我们这儿挪，说借点光。我爸说行啊，借一晚上收你两根萝卜条。

（笑声，远处有拖车经过）

采访：后来真收了？

周师傅：哪能呢。搬走那天她送来一小坛，到现在还在我妈阳台上腌蒜。

校记：受访人第二次听录音时，将“八三年”改为“八四年开春”。菜场门口照片背面写着“一九八四，元宵后第三日”，未注明拍摄人。""", 323),

    (r"""【地方版】舊線停駛後的第三年，車站又有人值夜班了

本報訊　昨晚九時許，南岸站候車室的燈一盞盞亮了起來。靠窗的長椅還在，牆上的時刻表卻換成了潮汐表。從本月起，這裡每逢大潮開放兩晚，供沿岸居民查閱歷年淹水範圍，並登記自家門前的積水深度。

「大家都說水到膝蓋，可是誰的膝蓋？」退休站長許明德拿出一支木尺，在月台邊示範怎麼讀數。他說，鐵道拆除前，工務段在站房外牆留下一枚銅釘，附近幾條巷子的地面高程，都能從那裡重新量起。

首批志工共二十六人，分成三組輪值。里辦公處提醒，照片背面請註明日期、時間及拍攝方向。若只記得大概年份，也可以帶著相簿到現場，對照當年的報紙和施工紀錄。""", 282),

    (r"""写真板 > 暗室用品 > 引き伸ばし機のピントが端でずれる

[128] 木曜の夜　6月12日 22:08
中央の粒子にピントを合わせると、印画紙の右下だけがぼんやりします。ネガを裏返しても位置は変わりません。レンズを替える前に確認できることはありますか。六切までは気づかなかったのですが、全紙に伸ばして初めて分かりました。

[129] 通りすがり　6月13日 07:41
まず台板の上でイーゼルだけを半回転させてみてください。ぼける場所が左上に移れば、紙を押さえる枠の方が怪しいです。うちでは裏に貼ってあった古いゴム足が一つ取れていました。

[130] 木曜の夜　6月14日 00:16
ご報告です。枠を回しても変化なし。ところがキャリアを抜いたら、奥の溝に短いフィルムの切れ端が挟まっていました。取り除いて焼き直したところ、四隅までくっきり出ました。先にレンズを注文しなくてよかったです。""", 318),

    (r"""Capítulo seis

Cuando Inés volvió al puerto, el reloj del almacén seguía marcando las cinco y veinte. Habían pintado de azul las puertas y quitado las letras de la fachada, pero a nadie se le había ocurrido sacar la escalera para poner el reloj en hora.

En el bolsillo llevaba la llave que su hermano le había mandado por correo. Pesaba tanto que, al caminar, le golpeaba la rodilla.

—Por ahí ya no se entra —le dijo una voz desde el muelle.

Era Julián, sentado en una caja de naranjas vacía, con el periódico abierto por la página de los anuncios. Inés le enseñó la llave.

—Entonces, ¿para qué me manda esto?

Julián dobló el diario con cuidado. Debajo de la caja asomaban dos ruedas diminutas.

—Para que me ayudes a llevarlo.

Al otro lado del almacén, donde antes guardaban las redes, había un piano vertical envuelto en una lona gris. Sobre la tapa alguien había dejado un vaso de agua con una ramita de hierbabuena. El agua todavía estaba fría.

Inés se acercó y levantó una esquina de la lona. La madera tenía una marca redonda, más clara que el resto, justo donde su madre solía apoyar la taza de café durante las clases.""", 357),

    (r"""Из записной книжки районного краеведа

Старая мельница стояла у левого берега, ниже деревянного моста. На плане 1908 года к ней ведёт дорога от почтовой станции. На более поздней копии дорога обрывается у реки, а на месте мельницы карандашом поставлен маленький крест.

В описи имущества за 1913 год упомянуты два жернова, весы с медными чашами и «шкаф большой, о трёх дверцах». Владелец расписался за всё, кроме шкафа. Рядом со строкой стоит помета: «Оставлен школе».

В школьном музее мне показали фотографию первого выпуска. За спинами учеников видна тёмная мебель. Если увеличить снимок, на средней дверце можно различить две светлые полоски. Такие же полоски остались на доске, из которой в шестидесятых годах сделали полку для географических карт.

Совпадение, конечно, ещё ничего не доказывает. Следовало бы найти счёт столяра. По словам бывшей заведующей, старые счета хранились не в конторе, а в ящике под сценой актового зала.""", 344),

    (r"""من أرشيف المدينة | عدد الخميس

كان سوق الكتب يفتح أبوابه صباح الجمعة فقط. وقبل أن يصل الباعة، كان أصحاب المقاهي يضعون الكراسي على جانبي الممر الطويل، فيجلس القراء عليها ويتركون حقائبهم تحت الطاولات. ولم يكن أحد يسأل عن ثمن الكتاب قبل أن يقلب الصفحة الأخيرة، بحثاً عن اسم صاحبه الأول أو تاريخ الشراء.

تقول ليلى، وهي تدير اليوم مكتبة صغيرة قرب المحطة، إن أباها كان يحتفظ بدفتر أزرق يسجل فيه أسماء من طلبوا كتباً لم يجدها في السوق. وكان إذا عثر على نسخة بعد شهور اتصل بصاحب الطلب، حتى لو كان ثمن المكالمة أكبر من ربحه في البيع.

وفي الصيف الماضي، حين نُقل السوق إلى الساحة الجديدة، عثرت ليلى بين أوراق الدفتر على رسالة قصيرة من طالب كان يبحث عن أطلس قديم. لم يكتب عنوانه، بل رسم خريطة الطريق من المدرسة إلى بيته، ووضع دائرة حول شجرة التوت عند الباب.""", 490),

    (r"""Aus dem Protokoll der Mitgliederversammlung vom 14. Mai

TOP 4: Nutzung des ehemaligen Güterschuppens

Frau Berger eröffnet die Aussprache um 19.35 Uhr. Von den 48 anwesenden Mitgliedern sind 45 stimmberechtigt. Der Antrag des Vorstands sieht vor, die westliche Hälfte des Gebäudes für zunächst zwei Jahre an die örtliche Fahrradwerkstatt zu vermieten. Die östliche Hälfte soll dem Verein als Lager und Veranstaltungsraum erhalten bleiben.

Herr Vogt weist darauf hin, dass der Zugang zum Hof bereits im vergangenen Winter mehrfach durch abgestellte Fahrzeuge versperrt war. Er beantragt, den im Lageplan schraffierten Streifen ausdrücklich von der Vermietung auszunehmen. Die Vorsitzende lässt zuerst über diesen Änderungsantrag abstimmen.

Ja: 31. Nein: 9. Enthaltungen: 5.

Der geänderte Hauptantrag wird mit 34 Ja-Stimmen bei 8 Gegenstimmen und 3 Enthaltungen angenommen. Die Schlüsselübergabe erfolgt erst nach gemeinsamer Abnahme der Trennwand. Die Kosten für den Einbau eines zweiten Stromzählers trägt die Mieterin.

Auf Nachfrage von Frau Klein stellt die Vorsitzende klar, dass die Werkstatt den Hof zur Anlieferung befahren, dort aber keine Fahrräder abstellen darf. Herr Vogt übernimmt es, die Grenze der Mietfläche vor der Übergabe gemeinsam mit der Werkstattleitung zu markieren.

Anlage 2: Grundriss im Maßstab 1:100, Stand 7. Mai. Die im Entwurf rot markierte Tür ist auf der genehmigten Zeichnung nicht mehr vorgesehen.""", 449),

    (r"""WEBVTT

00:02:14.120 --> 00:02:17.840
On entend très bien le train,
mais on ne le voit jamais.

00:02:18.060 --> 00:02:21.110
— Même en hiver ?
— Même en hiver.

00:02:22.500 --> 00:02:26.780
La ligne passe derrière la colline,
à deux kilomètres d'ici.

00:02:27.000 --> 00:02:31.200
Mon père disait qu'il savait l'heure
au bruit des wagons de marchandises.

00:02:32.100 --> 00:02:34.900
[Un sifflement au loin]

00:02:35.420 --> 00:02:39.620
Celui-là, c'est le premier
qui remonte de la vallée.

00:02:40.000 --> 00:02:44.840
Avant, il s'arrêtait pour prendre
les bidons de lait à la coopérative.

00:02:45.010 --> 00:02:48.260
— Vous y alliez à pied ?
— Avec la charrette, plutôt.

00:02:48.510 --> 00:02:53.000
À pied, avec vingt litres dans chaque main,
vous n'allez pas bien loin.""", 344),

    (r"""Catatan lapangan, Pulau Sela, 17 Februari

Pukul enam pagi air sudah surut sampai ke ujung dermaga. Dari jendela penginapan saya bisa melihat deretan patok bambu yang kemarin sore sama sekali tidak tampak. Di antara dua patok paling luar ada seutas tali merah. Pak Rudi bilang itu batas tempat perahu boleh berputar, bukan tanda kedalaman seperti yang saya kira.

Kami berangkat setelah sarapan, membawa dua gulung kertas gambar, pensil, dan salinan peta desa tahun 1987. Tujuan kami sebenarnya sederhana: mencocokkan nama teluk pada peta dengan nama yang dipakai sehari-hari oleh warga.

Di rumah pertama saja sudah ada tiga jawaban. Menurut ibu pemilik warung, nama yang tercetak di peta adalah nama kebun kelapa di belakang pantai. Anaknya memakai nama itu untuk seluruh dusun. Seorang nelayan yang sedang memperbaiki jaring menunjuk ke arah timur dan berkata, “Kalau orang sini bilang ke teluk, ya ke sana.”

Malamnya saya membatalkan rencana untuk membuat satu kolom berjudul “nama yang benar”. Sebagai gantinya saya menambahkan kolom untuk penutur, arah pandang, dan tempat kami berdiri ketika nama itu disebut.""", 403),

    (r"""도서관 소식 · 자료실에서 보내는 편지

지난달에 기증받은 잡지 가운데 표지는 같은데 내용이 조금씩 다른 책이 두 권 있었습니다. 둘 다 1978년 9월호로, 목차와 쪽수까지 똑같았습니다. 처음에는 한 권만 남기고 다른 한 권은 교환 목록에 올릴 생각이었습니다.

차이를 발견한 건 부록을 펼쳐 보던 자원봉사자였습니다. 한쪽에는 시내버스 노선도가, 다른 쪽에는 시외버스 시간표가 접혀 있었습니다. 뒤표지 안쪽의 광고도 달랐습니다. 작은 글씨로 인쇄된 판매처 주소를 따라가 보니 하나는 서울에서, 다른 하나는 부산에서 배포한 판본이었습니다.

두 권 모두 보존하기로 했습니다. 검색창에 잡지 이름을 입력한 다음 상세 정보의 ‘소장본 주기’를 열면 각 부록의 제목과 크기를 확인할 수 있습니다. 종이가 약해진 부분은 펼치지 않고 촬영했기 때문에 사진에서 일부 글자가 가려질 수 있습니다.""", 297),
)


# Each example uses symbols in context, never a synthetic list of token IDs.
SYMBOLS = (
    (r"""家庭群 · 周日 18:42

小满：我妈让我跟大家说一声，面包出炉了 🍞
小满：[图片]
舅舅：这不是上次那块砖吗😂
妈妈：这次能切开了！！！！
阿宁：哈哈哈哈哈哈🤣🤣🤣
小满：给你们听听声音
小满：[语音 6″]
姨妈：外面脆的，里面一撕一条一条的，漂亮 👍
姨妈：看得我都饿了 😍
舅舅：我刚说完就后悔了，给我留半个行吗🥺
妈妈：晚了，已经送给楼下小朋友啦 😉
舅舅：😭😭😭
阿宁：明早再烤一个呗，我带果酱过去
小满：别买！冰箱里还有两罐，草莓的和黄桃的
阿宁：收到收到 🙏
外婆：你们都来啊？那我把圆桌支起来
妈妈：好呀🥰
小满：外婆你别搬，等我到了弄
外婆：好 😊
外婆：路上慢点 ❤️
阿宁：明天见，晚安😘

周一 06:18
外婆：[图片]
小满：……桌子怎么已经支好了
外婆：我叫你外公搬的 🙂
阿宁：哈哈哈哈哈外公辛苦了
妈妈：谁到小区门口了？帮忙拿下牛奶，取件码我私发
舅舅：我，开门吧。还有昨天说好的半个面包呢？
小满：今早烤了新的！看袋子，画了个大大的❤那个
舅舅：✅ 已签收
舅舅：[照片]
妈妈：你拿的是蛋糕啊！""", 457),

    (r"""Race day update • 06:15

🌧️ We've moved check-in under the railway arches. Same street, opposite side. Follow the yellow flags from the tram stop. If you've already collected your number, go straight to the start pens.

📍 Start: Riverside Gate
🕗 08:00 — wheelchair race
🕣 08:30 — half marathon
🕘 09:00 — relay, first leg
🏁 Finish: South Pier, beside the clock tower

The towpath is slick this morning. Please slow down at the turn just after mile 4. Marshals in orange will be standing on both sides of the narrow section. No headphones on the bridge, please 🙏

11:47 · Edited
What a finish! 🔥 Just three seconds between the first two teams after 21 km. The result on the big screen is provisional. We're checking a missing chip time at the second exchange.

12:36
🥇 East End Striders 🇬🇧 1:14:08
🥈 Les Quais 🇫🇷 1:14:11
🥉 Porto Norte 🇵🇹 1:16:52

A special shout-out to our last relay team. All four runners are from the same family, and the youngest handed the baton to her grandad for the final stretch. The crowd on the pier went absolutely wild 👏👏👏

📸 Photos are up! Tap the little ⭐ on a picture to save it to your favourites. The volunteers' album is separate, so don't panic if you can't find yourself by bib number.

14:05 · Lost & found
🧤 One pair of purple gloves, a red rain jacket (size M) and a child's yellow umbrella are still at the finish desk. If you've gone home, send us a message and we'll put them aside for you.

Thanks for showing up in the rain. See you next spring! 💛""", 436),

    (r"""$ packctl build --profile release --jobs 4
✓ Read manifest: atlas.toml
✓ Validated 128 inputs
↳ 3 files changed since the previous build
↳ Reusing 125 cached objects

╭─ Pipeline ────────────────────────────────╮
│ Stage        Progress             Elapsed │
├───────────────────────────────────────────┤
│ Decode       ████████████████ 100%  0.82s │
│ Resample     ████████████░░░░  75%  2.43s │
│ Compress     ████████░░░░░░░░  50%  1.67s │
│ Write        ░░░░░░░░░░░░░░░░   0%     -- │
╰───────────────────────────────────────────╯

■ processed   ░ pending   ✔ complete
CPU  ▂▄▇██▇▄▄▇███▇▄▂▂   peak 382%
RSS  ▂▂▂▄▄▄▄▄▇▇▇████▇   peak 614 MiB

12:16:42  ✔ encode   north.pack  2.6 MiB
12:16:43  ✔ encode   south.pack  1.9 MiB
12:16:43  ➜ writing  atlas.idx

warning: duplicate display name "Central"
  ├── stops/central-east.json
  └── stops/central-west.json
  Using station identifiers for the index.

$ tree -L 2 dist
dist
├── atlas.idx
├── manifest.json
└── tiles
    ├── north.pack
    └── south.pack

1 directory, 4 files
✓ Verified all checksums
Finished in 5.08 s""", 330),

    (r"""A correction to Exercise 6, p. 48

The first printing has the inclusion sign facing the wrong way in part (b). For any function f: X → Y and subsets A, B ⊆ X, the correct statement is

    f[A ∩ B] ⊆ f[A] ∩ f[B].

Indeed, if y ∈ f[A ∩ B], there exists an x ∈ A ∩ B with f(x) = y. The same x witnesses both y ∈ f[A] and y ∈ f[B]. In the reverse direction the two witnesses need not coincide.

For example, take f: ℤ → ℕ₀, f(n) = |n|. With A = {−1} and B = {1}, we get A ∩ B = ∅ but f[A] ∩ f[B] = {1}. The element 1 belongs to both images even though 1 ∉ A.

The following conditions are equivalent:

① ∀ x, x′ ∈ X, f(x) = f(x′) ⇒ x = x′.
② ∀ A, B ⊆ X, f[A ∩ B] = f[A] ∩ f[B].
③ ∀ A, B ⊆ X, A ∩ B = ∅ ⇒ f[A] ∩ f[B] = ∅.

For ① ⇒ ② use uniqueness of the witness. The implication ② ⇒ ③ follows from f[∅] = ∅. Finally, if ① fails, there exist distinct points u ≠ v with the same image. Apply ③ to their singletons.

In short, two existential statements joined by ∧ may use different witnesses. Replacing them with one existential statement about a conjunction requires justification.

No such restriction is needed for unions: f[A ∪ B] = f[A] ∪ f[B] always holds, as membership on either side means ∃ x ∈ X such that f(x) = y and (x ∈ A ∨ x ∈ B).""", 417),

    (r"""【市民会館だより　秋号】小ホール改修に伴う催し物の会場変更について

１１月５日（土）から１２月１８日（日）まで、小ホールの天井と照明設備の工事を行います。すでに配布したチラシとは会場が異なりますので、ご注意ください。

◆１１月６日　市民写真展「窓の向こう」
　変更前：本館２Ｆ　展示室Ａ・Ｂ
　変更後：別館１Ｆ　ギャラリーＣ
　開場１０：００～１７：００（最終日は１５：３０まで）

◆１１月１２日　親子で作る紙芝居
　午前の部　１０：３０～１２：００　和室
　午後の部　１４：００～１５：３０　研修室Ｄ
　材料費　１組￥５００　※当日受付でお支払いください。

申込用紙の「参加区分」欄には、一般の方は「Ｇ」、学生の方は「Ｓ」とご記入ください。会員証をお持ちの方は、裏面の会員番号（例：ＫＹ－０２８６）もお願いします。

申込締切は各講座の１週間前です。往復はがきの宛先は、〒１２４－００９８　南町２丁目８番１号　市民会館「秋の講座」係。

〔交通〕ＪＲ南口より徒歩８分。駅前の工事により、旧バス停は郵便局の向かいに移りました。車いすをご利用の方は、西側のスロープからお入りいただけます。""", 455),

    (r"""Cuaderno de ruta · Etapa IV
Del molino viejo al mirador de la cantera

Distancia: 8,6 km  |  Desnivel: ↑ 310 m  ↓ 245 m
Tiempo en marcha: 2 h 40 min, sin contar la parada para comer.
Punto de encuentro: 42° 18′ 24″ N, 3° 41′ 06″ O.

En el mapa, la parte superior indica el norte. Las flechas del itinerario, en cambio, señalan la dirección que hay que tomar respecto al sentido de la marcha.

0,0 km  ↑  Salimos de la plaza por la calle del Horno.
0,4 km  ↗  En la bifurcación, tomamos la pista de la derecha. El ramal de la izquierda baja al río.
1,7 km  ↖  Dejamos atrás el depósito y subimos entre dos muros de piedra seca.
2,9 km  ←  Junto a la fuente, cruzamos el puente para visitar el molino. Son apenas 200 m de ida y vuelta, incluidos en la distancia total.
4,1 km  ↙  Al llegar al collado, damos un giro cerrado a la izquierda y seguimos las marcas blancas y verdes hasta la antigua caseta del guarda.
6,3 km  ↘  El sendero gira a la derecha y desciende por el pinar.
8,6 km  ◎  Fin de etapa. El autobús de regreso espera en el aparcamiento inferior.

Leyenda: ● núcleo habitado  ◇ refugio sin guarda  ▲ cumbre  ▣ aparcamiento  ⊕ cruce de caminos.

Nota de campo: en la edición anterior se indicaba un desvío a la altura del kilómetro cinco. La cerca ha desaparecido y ahora se sigue de frente.""", 457),

    (r"""Bridge Club Bulletin • Board 12

West deals. North–South vulnerable.

                       North
                       ♠ A 7 4
                       ♥ K J 8 3
                       ♦ 9 6
                       ♣ Q 10 5 2

West                                      East
♠ Q J 10 9 6                              ♠ 8 5
♥ 7 4                                     ♥ Q 10 9 6
♦ A 8 3                                   ♦ J 10 7 5 4
♣ 8 7 3                                   ♣ K 4

                       South
                       ♠ K 3 2
                       ♥ A 5 2
                       ♦ K Q 2
                       ♣ A J 9 6

West       North      East       South
Pass       Pass       Pass       1NT
Pass       2♣         Pass       2♦
Pass       3NT        All pass

Opening lead: ♠Q.

At our table South played low from dummy, won the second spade in hand and immediately led the ♣J. East took the king but had no spade left to return. That bought South a little time, but it didn't put the contract beyond doubt: West still held the ♦A as an entry to the long spades.

Several readers asked why North bothered with Stayman rather than raising directly to game. Look at the four hearts in dummy. Opposite four hearts in the South hand, North would have been interested in a major-suit contract. South’s 2♦ reply denied either four-card major; it promised nothing about diamonds.

Try it the other way round. Win the second spade with the king, cross to the ♥K and lead the ♣Q. If East covers, win with the ace. If East ducks, let the queen run and lead the ♣10 next.

Now count: four clubs, two hearts and two spades. Still only eight! Finish the clubs in hand and lead the ♦K while dummy still has the ♠A. West can take the ace and knock out your spade stopper, but the ♥A gets you back to the ♦Q. Cashing the ♠A before touching diamonds would let West run the suit.

The partnership played a 15–17 point no-trump. South has 17 and North 10; the decision at issue was how to play game, not whether to bid it.""", 456),

    (r"""Friday night stitch club • The little windows border

I finally found the graph paper I used for the blue sampler! This is the narrow band along the bottom, just above the hem. It looks rather different turned sideways, which is how it was printed in the fair programme.

Key
■ navy cotton, two strands
□ unstitched linen
◆ copper thread, one strand
○ ivory bead, attached after washing

          repeat over 12 squares
          ┌────────────┐
row 09    │□□□□□◆□□□□□□│
row 08    │□□□□■□■□□□□□│
row 07    │□□□■□□□■□□□□│
row 06    │□□■□□□□□■□□□│
row 05    │□◆□□□○□□□◆□□│
row 04    │□□■□□□□□■□□□│
row 03    │□□□■□□□■□□□□│
row 02    │□□□□■□■□□□□□│
row 01    │□□□□□◆□□□□□□│
          └────────────┘

Start at the bottom left and read each row from left to right. The two empty columns on the right are part of the repeat. I left them off my first attempt and had to unpick an entire evening’s work.

For the pouch in the photograph I worked seven repeats, leaving six squares clear at either end. That gives a total width of 96 squares. On 16-count linen, working over one thread, the marked section measures six inches.

If you’re sorting the beads before you start, count one for each window, not one for each point. Seven repeats take 7 beads, 28 copper stitches and 84 navy stitches. I used about ¼ of a skein of navy and a little less than ½ a metre of copper thread.

If you’re using the metallic floss, cut short lengths. Mine started to fray at the eye of the needle after the third diamond. A tiny knot on the back also showed through the pale fabric, so I tucked the ends under the navy stitches instead.""", 470),
)


# Rewritten scenarios from the imatrix V6 candidate pool, with synthetic tool results.
TOOL_DIALOGUES = (
    (r"""System: <tools>
[{"name":"order_status","parameters":{"type":"object","properties":{"order_id":{"type":"string"}},"required":["order_id"]}},{"name":"track","parameters":{"type":"object","properties":{"waybill":{"type":"string"}},"required":["waybill"]}}]
</tools>

User: 客户催单，说 ORD789456 签收了，拆开却只有两台显示器。帮我核一下少的那台在哪儿，再写段能直接发给客户的话。别把内部备注贴出去。

Assistant: <tool_call>
{"name":"order_status","arguments":{"order_id":"ORD789456"}}
</tool_call>

User: <tool_response>
{"order_id":"ORD789456","items":[{"sku":"M27","name":"27 英寸显示器","qty":3}],"shipments":[{"waybill":"SF8042","qty":2,"status":"delivered"},{"waybill":"SF8043","qty":1,"status":"in_transit"}],"internal_note":"东仓缺货，余量由南仓调拨"}
</tool_response>

Assistant: <tool_call>
{"name":"track","arguments":{"waybill":"SF8043"}}
</tool_call>

User: <tool_response>
{"waybill":"SF8043","events":[{"at":"2026-12-23T17:46:00+08:00","event":"已揽收"},{"at":"2026-12-24T05:32:00+08:00","event":"到达苏州分拨中心"}],"eta":"2026-12-25","delivery_slot":null}
</tool_response>

Assistant: 您好，查到您这笔订单分了两个包裹。已签收的 SF8042 里是两台，第三台单独寄出，运单号是 SF8043。包裹已于 12 月 24 日早上 5:32 到达苏州分拨中心，预计 25 日送达。让您多等了一趟，抱歉。

User: 客户问明天上午能不能装机。按现在的物流信息怎么回？

Assistant: 物流预计 25 日送到，目前还没给出具体时段。要是三台得一起装，建议您等第三台开始派送、跟快递员确认时间后再约师傅。""", 591),
    (r"""System: <tools>
[{"name":"referrals","description":"Monthly referral traffic in UTC, grouped by hostname. Pass next unchanged as cursor. A null cursor ends the result set.","parameters":{"type":"object","properties":{"site":{"type":"string"},"month":{"type":"string"},"cursor":{"type":"string"}},"required":["site","month"]}}]
</tools>

User: I’m reviewing our November 2026 referrals to docs.example.org. Which source had the most purchases per 100 sessions? Leave out anything under example.org and ignore sites with fewer than 100 sessions.

Assistant: <tool_call>
{"name":"referrals","arguments":{"site":"docs.example.org","month":"2026-11"}}
</tool_call>

User: <tool_response>
{"columns":["domain","sessions","purchases"],"rows":[["shop.example.org",307,55],["news.example.net",840,42],["go.example.com",48,7]],"next":"p2+ab/c="}
</tool_response>

Assistant: <tool_call>
{"name":"referrals","arguments":{"site":"docs.example.org","month":"2026-11","cursor":"p2+ab/c="}}
</tool_call>

User: <tool_response>
{"columns":["domain","sessions","purchases"],"rows":[["forum.example.com",125,10],["guide.example.net",100,7]],"next":null}
</tool_response>

Assistant: **forum.example.com** led with 8 purchases per 100 sessions. The guide just cleared the cutoff.

| Referrer | Sessions | Purchases | Per 100 |
|---|---:|---:|---:|
| forum.example.com | 125 | 10 | 8.0 |
| guide.example.net | 100 | 7 | 7.0 |
| news.example.net | 840 | 42 | 5.0 |

I left out shop.example.org (internal) and go.example.com (48 sessions).

User: The slide says “8% of visitors bought something.” Can we say that?

Assistant: No. Ten purchases could include repeat orders, and one visitor can start several sessions. Use “10 purchases from 125 referred sessions.” For a buyer percentage, we’d need distinct buyers and distinct referred visitors over the same period.""", 548),
    (r"""System: <tools>
[{"name":"v1_textlanguage","description":"Detect the language of one subtitle. Returns a language code and a confidence score from 0 to 1.","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}]
</tools>

User: Przy imporcie napisów do filmu pomieszały mi się ścieżki. W jakich językach są kwestie „Привет, мир” i „Cześć, świat”? Zwróć tylko tablicę JSON z kodami ISO 639-1, w tej samej kolejności.

Assistant: <tool_call>
{"name":"v1_textlanguage","arguments":{"text":"Привет, мир"}}
</tool_call>
<tool_call>
{"name":"v1_textlanguage","arguments":{"text":"Cześć, świat"}}
</tool_call>

User: <tool_response>
{"text":"Привет, мир","language":"ru","confidence":0.997}
</tool_response>

User: <tool_response>
{"text":"Cześć, świat","language":"pl","confidence":0.986}
</tool_response>

Assistant: ["ru","pl"]

User: A samo „no”? Jeśli pewność jest poniżej 80%, wpisz „und”.

Assistant: <tool_call>
{"name":"v1_textlanguage","arguments":{"text":"no"}}
</tool_call>

User: <tool_response>
{"text":"no","language":"es","confidence":0.42,"alternatives":["en","it","pl"]}
</tool_response>

Assistant: ["und"]

User: To fragment zdania „No dobrze, chodźmy już”. Sprawdź całą kwestię. Do pliku SRT potrzebuję tekstu bez żadnych zmian, a kod języka zapiszę osobno.

Assistant: <tool_call>
{"name":"v1_textlanguage","arguments":{"text":"No dobrze, chodźmy już"}}
</tool_call>

User: <tool_response>
{"text":"No dobrze, chodźmy już","language":"pl","confidence":0.994}
</tool_response>

Assistant: {"language":"pl","text":"No dobrze, chodźmy już"}""", 564),
    (r"""System: <tools>
[{"name":"update_settings","parameters":{"type":"object","properties":{"profile":{"type":"string"},"audio_level":{"type":"integer"},"subtitle_language":{"type":"string"},"display_brightness":{"type":"integer"}},"required":["profile"]}},{"name":"set_rating_limit","parameters":{"type":"object","properties":{"profile":{"type":"string"},"rating":{"type":"string"}},"required":["profile","rating"]}}]
</tools>

User: En el perfil «Sala», pon el volumen al 50 %, el brillo al 70 % y los subtítulos en inglés. Limita también las películas a PG-13.

Assistant: <tool_call>
{"name":"update_settings","arguments":{"profile":"Sala","audio_level":50,"display_brightness":70,"subtitle_language":"en"}}
</tool_call>

User: <tool_response>
{"ok":true,"profile":"Sala","applied":{"audio_level":50,"display_brightness":70,"subtitle_language":"en"}}
</tool_response>

Assistant: <tool_call>
{"name":"set_rating_limit","arguments":{"profile":"Sala","rating":"PG-13"}}
</tool_call>

User: <tool_response>
{"ok":false,"error":{"code":"PIN_REQUIRED","message":"Confirm on the TV"},"current_rating":null}
</tool_response>

Assistant: El perfil «Sala» ya tiene el volumen al 50 %, el brillo al 70 % y los subtítulos en inglés. **El límite PG-13 no está activo.** Para confirmar el cambio, introduce el PIN en el televisor.

User: ¿Te paso el PIN por aquí?

Assistant: No, introdúcelo en el televisor. No hace falta que me lo envíes.

User: Al final cancelé la confirmación. ¿Tengo que volver a ajustar los subtítulos?

Assistant: No. El televisor confirmó los subtítulos en inglés en la primera operación. Solo quedó pendiente el límite de edad. Hasta que lo actives, el perfil «Sala» seguirá sin filtro de clasificación.""", 506),
)


BASE = ((CALIBRATION_TEXT.strip(), 8192),)
MIXED = BASE + ARTICLES + DIALOGUES
EXTENDED = MIXED + TECHNICAL + PRACTICE
MULTILINGUAL = EXTENDED + tuple((doc, 1024) for doc in NEMOTRON)
MULTILINGUAL_V2 = MULTILINGUAL + tuple((doc, 2048) for doc in NEMOTRON_V2)
PRETRAIN_77 = MULTILINGUAL_V2 + PRETRAIN
SYMBOLS_85 = PRETRAIN_77 + SYMBOLS
DEFAULT_PRESET = "tools"
PRESETS = {
    "base": BASE,
    "articles": BASE + ARTICLES,
    "dialogues": BASE + DIALOGUES,
    "mixed": MIXED,
    "technical": MIXED + TECHNICAL,
    "practice": MIXED + PRACTICE,
    "extended": EXTENDED,
    "multilingual": MULTILINGUAL,
    "multilingual-v2": MULTILINGUAL_V2,
    "extended-pretrain": EXTENDED + PRETRAIN,
    "pretrain": PRETRAIN_77,
    "symbols": SYMBOLS_85,
    "tools": SYMBOLS_85 + TOOL_DIALOGUES,
}


def vocabulary(path):
    if path is None:
        path = Path.cwd() / "rwkv_vocab_v20230424.txt"
        if not path.is_file():
            path = Path.home() / ".cache/rwkv7" / path.name
        if not path.exists():
            print(
                "Downloading RWKV World vocabulary; use --vocab for offline mode.",
                flush=True,
            )
            with urllib.request.urlopen(VOCAB_URL, timeout=30) as r:
                data = r.read(2000000)
            if hashlib.sha256(data).hexdigest() != VOCAB_SHA:
                raise ValueError("Vocabulary download failed SHA-256 check")
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != VOCAB_SHA:
        raise ValueError(f"RWKV vocabulary SHA-256 mismatch: {path}")
    table = {}
    for line in data.decode().splitlines():
        idx, rest = line.split(" ", 1)
        value = ast.literal_eval(rest.rsplit(" ", 1)[0])
        table[value.encode() if isinstance(value, str) else value] = int(idx)
    return table


def sequences(args, table):
    rows = rows_with_bos(args, table)
    if args.no_bos:
        if any(len(row) < 2 for row in rows):
            raise ValueError("--no-bos would leave an empty sequence")
        rows = [row[1:] for row in rows]
    if getattr(args, "append_calibration", None):
        # Keep the original whitespace. Split IDs, not text: a boundary may bisect UTF-8.
        ids = encode_text(args.append_calibration.read_bytes().decode("utf8"), table)
        rows.extend(ids[int(args.no_bos):].split(65536))
    return rows


def rows_with_bos(args, table):
    if args.preset:
        return [
            encode_text(doc, table, length, exact=True)
            for doc, length in PRESETS[args.preset]
        ]
    if not args.tokens:
        return [probes(args, table)]
    rows = torch.load(args.tokens, weights_only=True, map_location="cpu")
    if isinstance(rows, torch.Tensor) and rows.ndim == 1:
        rows = [rows[: args.length]]
    elif isinstance(rows, torch.Tensor) and rows.ndim == 2:
        rows = rows.unbind()
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("--tokens expects 1D, [batch, time] or a list of 1D tensors")
    for ids in rows:
        if (
            not isinstance(ids, torch.Tensor)
            or ids.ndim != 1
            or ids.dtype not in (torch.int32, torch.int64)
            or not ids.numel()
            or ids.min() < 0
            or ids.max() >= 65536
            or ids[0] != 0
        ):
            raise ValueError(
                "Each sequence must contain valid integer IDs and start with BOS=0"
            )
    if sum(map(len, rows)) != args.length:
        raise ValueError("--length must equal the total positions across sequences")
    return [x.long() for x in rows]


def probes(args, table):
    docs = (
        [f.read_text(encoding="utf8") for f in args.calibration]
        if args.calibration
        else [CALIBRATION_TEXT]
    )
    return encode_text("\n\n".join(d.strip() for d in docs), table, args.length)


def encode_text(text, table, length=None, exact=False):
    # RWKV World: greedy longest byte prefix, not character-wise splitting.
    lengths = {}
    for token in table:
        lengths.setdefault(token[0], set()).add(len(token))
    lengths = {k: sorted(v, reverse=True) for k, v in lengths.items()}
    if not text.strip():
        raise ValueError("empty calibration corpus")
    b = text.encode()
    ids = [0]
    i = 0
    while length is None or len(ids) < length:
        if i >= len(b):
            if length is None:
                break
            raise ValueError(
                f"Calibration input provides {len(ids)} positions; need {length}. Supply additional files or reduce --length."
            )
        for size in lengths[b[i]]:
            if i + size <= len(b) and (idx := table.get(b[i : i + size])) is not None:
                ids.append(idx)
                i += size
                break
        else:
            raise ValueError("tokenization failed")
    if exact and i != len(b):
        raise ValueError("Built-in document exceeds its token budget")
    return torch.tensor(ids)


@triton.jit
def _wkv(R, W, K, V, A, B, Y, STATE, T, C: tl.constexpr):
    # A program carries a single FP32 row through the entire chunk.
    row = tl.program_id(0)
    batch = tl.program_id(1)
    col = (row // 64) * 64 + tl.arange(0, 64)
    address = STATE + (batch * C + row) * 64 + tl.arange(0, 64)
    s = tl.load(address)
    for t in range(T):
        pos = (batch * T + t) * C
        idx = pos + col
        decay = tl.exp(-0.6065306597 * tl.load(W + idx).to(tl.float32))
        sa = tl.sum(s * tl.load(A + idx).to(tl.float32), 0)
        s = (
            s * decay
            + sa * tl.load(B + idx).to(tl.float32)
            + tl.load(V + pos + row).to(tl.float32) * tl.load(K + idx).to(tl.float32)
        )
        tl.store(Y + pos + row, tl.sum(s * tl.load(R + idx).to(tl.float32), 0))
    tl.store(address, s)


def layer(x, first, z, i, chunk, batch=1, observe=None, stop_before=None):
    # Streaming prefill: never reset at a chunk boundary. x is updated in place.
    c = x.shape[1]
    h = {}

    def proj(role, inp):
        if observe is not None:
            observe(role, inp)
            return F.linear(inp, z[role + ".weight"])
        a = inp.float()
        if role not in h:
            h[role] = a.T @ a
        else:
            h[role].addmm_(a.T, a)
        return F.linear(inp, z[role + ".weight"])

    def norm(x, name):
        return F.layer_norm(x, (c,), z[name + ".weight"], z[name + ".bias"])

    def shift(u, prev):
        rows = u.view(batch, -1, c)
        shifted = torch.cat((prev, rows[:, :-1]), dim=1)
        return shifted.view_as(u) - u, rows[:, -1:]

    # A long row may span chunks. Short rows in a batch always fit in one chunk.
    assert batch == 1 or (len(x) <= chunk and len(x) % batch == 0)
    state = torch.zeros(batch, c, 64, device=x.device)
    prev_t = prev_c = x.new_zeros(batch, 1, c)
    a = {k[4:]: v for k, v in z.items() if k.startswith("att.")}
    for xx, v0 in zip(x.split(chunk), first.split(chunk)):
        u = norm(xx, "ln1")
        diff, prev_t = shift(u, prev_t)
        xr, xw, xk, xv, xa, xg = (u + diff * a["x_" + key] for key in "rwkvag")
        r = proj("att.receptance", xr)
        k = proj("att.key", xk)
        v = proj("att.value", xv)
        w = torch.sigmoid(a["w0"] + torch.tanh(xw @ a["w1"]) @ a["w2"])
        gate = torch.sigmoid(a["a0"] + (xa @ a["a1"]) @ a["a2"])
        g = torch.sigmoid(xg @ a["g1"]) @ a["g2"]
        kk = F.normalize((k * a["k_k"]).view(-1, 64), dim=-1, eps=1e-6).view_as(k)
        k = k * (1 + (gate - 1) * a["k_a"])
        if i == 0:
            v0.copy_(v)
        else:
            v = v + (v0 - v) * torch.sigmoid(a["v0"] + (xv @ a["v1"]) @ a["v2"])
        y = torch.empty_like(v)
        _wkv[(c, batch)](
            r, w, k, v, -kk, kk * gate, y, state, len(u) // batch, c, num_warps=1
        )
        y = F.group_norm(y, c // 64, a["ln_x.weight"], a["ln_x.bias"], eps=64e-5)
        skip = (r * k * a["r_k"].flatten()).view(-1, 64).sum(1, True) * v.view(-1, 64)
        att = (y + skip.view_as(v)) * g
        if stop_before == "att.output":
            observe("att.output", att)
            continue
        xx.add_(proj("att.output", att))
        u = norm(xx, "ln2")
        diff, prev_c = shift(u, prev_c)
        f = proj("ffn.key", u + diff * z["ffn.x_k"])
        hidden = torch.relu(f).square()
        if stop_before == "ffn.value":
            observe("ffn.value", hidden)
            continue
        xx.add_(proj("ffn.value", hidden))
    return {r: s.div_(len(x)) for r, s in h.items()}


def calibration_layer(x, first, z, i, chunk, lengths, observe=None, stop_before=None):
    # Share only the token-weighted second moments, never recurrent state.
    start = j = 0
    total = {}
    while j < len(lengths):
        width = lengths[j]
        batch = 1
        while (
            j + batch < len(lengths)
            and lengths[j + batch] == width
            and (batch + 1) * width <= chunk
        ):
            batch += 1
        end = start + width * batch
        part = layer(x[start:end], first[start:end], z, i, chunk, batch, observe, stop_before)
        if end - start == len(x):
            return part
        weight = (end - start) / len(x)
        for role, gram in part.items():
            if role in total:
                total[role].add_(gram, alpha=weight)
            else:
                total[role] = gram.mul_(weight)
        start, j = end, j + batch
    return total


def fit(x, importance, limit=15, search_grid=False, group_weight=False):
    if limit == 127:
        # feedback() interleaves whole 256-weight slices, not individual Q8 blocks.
        return fit8(x, importance, groups=8)
    if limit == 63:
        return fit6(x, importance, search_grid)
    # Rows of superblocks; each contains 8 groups of 32.
    x = x.view(x.shape[0], -1, 8, 32)
    h = importance.view(1, -1, 8, 32)
    group_power = h.mean(-1, keepdim=True)
    h = h / group_power
    mean = (x * h).mean(-1, keepdim=True)
    xmin = x.amin(-1, keepdim=True).clamp_max(0)
    xmax = x.amax(-1, keepdim=True).clamp_min(0)
    best = torch.full_like(mean, torch.inf)
    ds, ms = torch.zeros_like(mean), torch.zeros_like(mean)
    for clip in (1.0, 0.94, 0.86, 0.78):
        d = ((xmax - xmin) * (clip / limit)).clamp_min(1e-9)
        m = -xmin * clip
        for _ in range(4):
            q = ((x + m) / d).round().clamp_(0, limit)
            loss = ((q * d - m - x).square() * h).sum(-1, keepdim=True)
            win = loss < best
            best = torch.minimum(loss, best)
            ds, ms = torch.where(win, d, ds), torch.where(win, m, ms)
            # Weighted linear regression x = d*q - m with m >= 0.
            qm = (q * h).mean(-1, keepdim=True)
            var = ((q - qm).square() * h).mean(-1, keepdim=True)
            slope = (((q - qm) * (x - mean)) * h).mean(
                -1, keepdim=True
            ) / var.clamp_min(1e-12)
            d = torch.where((var > 1e-8) & (slope > 0), slope, d)
            m = (d * qm - mean).clamp_min_(0)
    # Round the two shared multipliers before selecting the six-bit subscales.
    best.fill_(torch.inf)
    scale, minimum = ds, ms
    for top in (63, 60):
        dd = (ds.amax(-2, keepdim=True) / top).half().clamp_min_(2**-24).float()
        dm = (ms.amax(-2, keepdim=True) / top).half().clamp_min_(2**-24).float()
        for shift in (0, -1, 1):
            sd = ((ds / dd).round() + shift).clamp_(1, 63)
            d = sd * dd
            # Keep the midpoint near the original one when adjusting d.
            sm = ((ms + (d - ds) * (limit / 2)) / dm).round().clamp_(0, 63)
            # A one-unit change in the stored minimum can change which codes round up.
            for offset in ((0, -1, 1) if search_grid else (0,)):
                m = sm * dm if offset == 0 else (sm + offset).clamp_(0, 63) * dm
                q = ((x + m) / d).round().clamp_(0, limit)
                loss = (((q * d - m).half().float() - x).square() * h).sum(-1, keepdim=True)
                win = loss < best
                best = torch.minimum(loss, best)
                scale = torch.where(win, d, scale)
                minimum = torch.where(win, m, minimum)
        # Normalization cancels within a group, but not across the eight
        # groups that must agree on a single pair of FP16 multipliers.
        block_loss = (best * group_power if group_weight else best).sum(-2, True)
        if top == 63:
            # A superblock must choose both multipliers together.
            first = block_loss, scale, minimum, dd, dm
            best = torch.full_like(best, torch.inf)
    take = first[0] <= block_loss
    d, m, dd, dm = [
        torch.where(take, a, b) for a, b in zip(first[1:], (scale, minimum, dd, dm))
    ]
    return ((x + m) / d).round().clamp_(0, limit), d, m, dd, dm


def refine(w, h, q, d, m, iterations, limit=15):
    # Simultaneous coordinate descent. Check the full row's actual covariance
    # objective so interactions between proposed changes cannot worsen the row.
    def residual(code):
        return (code * d - m).half().float().view_as(w) - w

    def objective(e):
        grad = e @ h
        return grad, (grad * e).sum(1, True)

    diag = h.diagonal()
    err = residual(q)
    grad, loss = objective(err)
    for i in range(iterations):
        width = 32 if i < iterations // 2 else 128
        change = (-grad / diag).view_as(q)
        proposal = (q + change / d).round().clamp_(-127 if limit == 127 else 0, limit)
        delta = residual(proposal) - err
        gain = -(2 * grad + delta * diag) * delta
        loc = gain.view(len(w), -1, width).argmax(-1, True)
        prev = q.view(len(w), -1, width)
        candidate = prev.scatter(
            -1, loc, proposal.view_as(prev).gather(-1, loc)
        ).view_as(q)
        trial = residual(candidate)
        g, val = objective(trial)
        use = val < loss
        q = torch.where(use[:, :, None, None], candidate, q)
        loss = torch.minimum(loss, val)
        err, grad = torch.where(use, trial, err), torch.where(use, g, grad)
    return q


def pack(q, d, m, dd, dm, limit=15):
    s = (d / dd).round().byte().reshape(-1, 8)
    z = (m / dm).round().byte().reshape(-1, 8)
    scales = torch.cat(
        (
            s[:, :4] | ((s[:, 4:] >> 4) << 6),
            z[:, :4] | ((z[:, 4:] >> 4) << 6),
            (s[:, 4:] & 15) | ((z[:, 4:] & 15) << 4),
        ),
        1,
    )
    codes = q.byte().view(-1, 4, 2, 32)
    pairs = (codes[:, :, 0] & 15) | (codes[:, :, 1] << 4)
    mult = torch.cat((dd.reshape(-1, 1), dm.reshape(-1, 1)), 1).half().view(torch.uint8)
    if limit == 31:
        shifts = torch.arange(8, device=q.device, dtype=torch.uint8).view(1, 8, 1)
        high = ((codes.view(-1, 8, 32) >> 4) << shifts).sum(1, dtype=torch.uint8)
        return torch.cat((mult, scales, high, pairs.reshape(-1, 128)), 1).view(
            len(q), -1
        )
    return torch.cat((mult, scales, pairs.reshape(-1, 128)), 1).view(len(q), -1)


def refit_scales(w, h, q, d, m, dd, dm):
    # Hold the codes and 6-bit subscales fixed. Solve for two multipliers
    # per 256 columns, using the full residual but block-diagonal curvature.
    n = w.shape[1] // 256
    blocks = h.view(n, 256, n, 256).diagonal(dim1=0, dim2=2).movedim(-1, 0)
    sd, sm = (d / dd).round(), (m / dm).round()
    a = (sd * q).flatten(2).transpose(0, 1)
    b = (-sm).expand_as(q).flatten(2).transpose(0, 1)
    ah, bh = a @ blocks, b @ blocks

    def dot(x, y):
        return (x * y).sum(-1).T[:, :, None, None]

    aa, ab, bb = dot(a, ah), dot(a, bh), dot(b, bh)
    det = aa * bb - ab.square()
    error = (q * d - m).half().float().view_as(w) - w
    row_grad = error @ h
    grad = row_grad.view(len(w), n, 256).transpose(0, 1)
    ga, gb = dot(a, grad), dot(b, grad)
    ok = det > 1e-6 * aa * bb
    new_dd = dd + (ab * gb - bb * ga) / det.clamp_min(1e-30)
    new_dm = dm + (ab * ga - aa * gb) / det.clamp_min(1e-30)
    ok = ok & (new_dd > 0) & (new_dm > 0) & (new_dd <= 65504) & (new_dm <= 65504)
    new_dd = torch.where(ok, new_dd, dd).half().clamp_min_(2**-24).float()
    new_dm = torch.where(ok, new_dm, dm).half().clamp_min_(2**-24).float()
    new_d, new_m = sd * new_dd, sm * new_dm
    trial = (q * new_d - new_m).half().float().view_as(w) - w
    # Simultaneous updates interact across blocks. Accept only after FP16 rounding.
    use = ((trial @ h) * trial).sum(1) < (row_grad * error).sum(1)
    return [
        torch.where(use[:, None, None, None], new, old)
        for new, old in zip((new_d, new_m, new_dd, new_dm), (d, m, dd, dm))
    ]


def make_block_fitter():
    # Reuse only the fixed-size fit within one serial quantization run. The
    # varying Cholesky slices and triangular solves stay outside the graph.
    @lru_cache(maxsize=4)
    def capture(rows, device, limit, search_grid, group_weight):
        x = torch.ones((rows, 256), device=device, dtype=torch.float32)
        diag = torch.ones(256, device=device, dtype=torch.float32)
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=device)
        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(2):
                fit(x, diag, limit, search_grid, group_weight)
        current.wait_stream(stream)
        with torch.cuda.graph(graph, stream=stream):
            result = fit(x, diag, limit, search_grid, group_weight)
        return graph, x, diag, result

    def replay(x, importance, limit, search_grid, group_weight):
        if not x.is_cuda or x.shape[1] != 256 or x.dtype != torch.float32:
            return fit(x, importance, limit, search_grid, group_weight)
        graph, data, diag, result = capture(len(x), x.device, limit, search_grid, group_weight)
        data.copy_(x)
        diag.copy_(importance)
        graph.replay()
        # feedback() keeps all blocks until the row is complete. Never alias
        # the graph outputs that the next replay will overwrite.
        return tuple(v.clone() for v in result)

    return replay


def feedback(w, h, limit=15, search_grid=False, max_span="full", group_weight=False, fit_block=fit):
    # Reverse Cholesky over independent spans of GGUF superblocks.
    k = w.shape[1]
    span = k if max_span == "full" else min(max_span, k & -k)
    blocks = (
        h.view(k // span, span, k // span, span).diagonal(dim1=0, dim2=2).movedim(-1, 0)
    )
    u = torch.linalg.cholesky(blocks.flip((1, 2))).flip((1, 2)).contiguous()
    x = w.reshape(len(w), -1, span).transpose(0, 1)
    err = torch.empty_like(x)
    parts = []
    for i in range(0, span, 256):
        s = slice(i, i + 256)
        a = u[:, s, s].contiguous()
        target = x[:, :, s]
        if i:
            rhs = err[:, :, :i] @ u[:, :i, s]
            target = target - torch.linalg.solve_triangular(
                a, rhs, upper=True, left=False
            )
        imp = a.square().sum(-1)
        data = fit_block(
            target.transpose(0, 1).reshape(len(w), -1).contiguous(),
            imp.flatten(),
            limit,
            search_grid=search_grid,
            group_weight=group_weight,
        )
        q, d, m = data[:3]
        y = (q * d - m).half().float().reshape(len(w), -1, 256).transpose(0, 1)
        err[:, :, s] = y - x[:, :, s]
        parts.append(data)
    return [torch.stack(items, 2).flatten(1, 2) for items in zip(*parts)]


def quant(w, h, args, compensate=False, refit=False):
    bits = args.bits
    limit = {4: 15, 5: 31, 6: 63, 8: 127}[bits]
    h = h / h.diag().mean().clamp_min(1e-12)
    h.diagonal().add_(args.damp)
    search_grid = getattr(args, "search_min", False) or getattr(args, "search_q6", False)
    group_weight = getattr(args, "group_weight", False)
    q, d, m, *scales = (
        feedback(w, h, limit, search_grid, getattr(args, "feedback_span", "full"), group_weight,
                 getattr(args, "_fit_block", fit))
        if compensate
        else fit(w.contiguous(), h.diagonal().contiguous(), limit, search_grid, group_weight)
    )
    if args.steps:
        q = refine(w, h, q, d, m, args.steps, limit)
    if refit:
        d, m, *scales = refit_scales(w, h, q, d, m, *scales)
        if args.steps:
            q = refine(w, h, q, d, m, min(args.steps, 6), limit)
    if bits == 8:
        packed = pack8(q, d)
    elif bits == 6:
        packed = pack6(q, d, *scales)
    else:
        packed = pack(q, d, m, *scales, limit)
    return packed, (q * d - m).half().view_as(w)


def order(w, layers):
    features = []
    for name in [f"blocks.{i}.{r}.weight" for i in range(layers) for r in INPUTS] + [
        "head.weight"
    ]:
        f = w[name].cuda().float().square().mean(0).clamp_min(1e-20).log()
        features.append(f - f.mean())
    features = torch.stack(features, 1).cpu()

    def split(idx):
        if len(idx) == 64:
            return idx
        group = features[idx]
        axis = group.var(0).argmax()
        ids = idx[group[:, axis].argsort(stable=True)]
        return torch.cat(
            [
                split(t)
                for t in ids.split(
                    [len(idx) // 128 * 64, len(idx) - len(idx) // 128 * 64]
                )
            ]
        )

    return split(torch.arange(features.shape[0])).cuda()


def permute(z, h, p):
    for r in INPUTS:
        z[r + ".weight"] = z[r + ".weight"][:, p].contiguous()
        h[r] = h[r][p][:, p].contiguous()
    for k in [
        "att.output.weight",
        "ffn.value.weight",
        "ln1.weight",
        "ln1.bias",
        "ln2.weight",
        "ln2.bias",
        "att.w1",
        "att.a1",
        "att.g1",
        "att.v1",
        "ffn.x_k",
    ]:
        z[k] = z[k].index_select(0, p)
    for letter in "rwkvag":
        key = "att.x_" + letter
        z[key] = z[key].index_select(-1, p)


def fit6(x, importance=None, search_grid=False):
    # Q6_K has 16 groups per superblock. Its signed 8-bit group scale
    # multiplies a shared FP16 scale; stored element codes are biased by 32.
    w = x.float().reshape(len(x), -1, 16, 16)
    if importance is None:
        h = 1.0
    else:
        h = importance.view(1, -1, 16, 16)
        h = h / h.mean(-1, keepdim=True)
    peak = w.gather(-1, w.abs().argmax(-1, True))
    unit = -peak / 32
    unit = torch.where(unit == 0, 1e-9, unit)

    def codes(s):
        return (w / s).round().clamp(-32, 31)

    best = torch.full_like(unit, torch.inf)
    scale = unit
    for factor in (1.0, 1.02, 1.05, 1.10):
        s = factor * unit
        for _ in range(3):
            q = codes(s)
            cost = ((q * s - w).square() * h).sum(-1, True)
            scale = torch.where(cost < best, s, scale)
            best = torch.minimum(cost, best)
            s = (q * w * h).sum(-1, True) / (q.square() * h).sum(-1, True).clamp_min(
                1e-12
            )
            s = torch.where(s == 0, unit, s)
    peak_scale = scale.abs().amax(-2, True)
    # Shift the shared FP16 grid; only whole 256-weight blocks may switch grids.
    for top in ((127, 124, 120, 116) if search_grid else (127,)):
        grid = (peak_scale / top).half().clamp_min(2**-24).float()
        best.fill_(torch.inf)
        for offset in (0, -1, 1, -2, 2):
            mult = ((scale / grid).round() + offset).clamp(-128, 127)
            mult = torch.where(mult == 0, 1.0, mult)
            s = mult * grid
            q = codes(s)
            loss = (((s * q).half().float() - w).square() * h).sum(-1, True)
            use = loss < best
            if offset == 0:
                sub = mult
            else:
                sub = torch.where(use, mult, sub)
            best = torch.minimum(best, loss)
        score = best.sum(-2, True)
        if top == 127:
            winner, d, selected = score, grid, sub
        else:
            take = score < winner
            d, selected = torch.where(take, grid, d), torch.where(take, sub, selected)
            winner = torch.minimum(winner, score)
    step = selected * d
    return codes(step) + 32, step, 32 * step, d


def pack6(q, step, d):
    sub = (step / d).round()
    v = q.byte()
    lo = (v & 15).view(-1, 2, 2, 64)
    low = (lo[:, :, 0] | (lo[:, :, 1] << 4)).flatten(1)
    h = (v >> 4).view(-1, 2, 4, 32)
    high = (
        h[:, :, 0] | (h[:, :, 1] << 2) | (h[:, :, 2] << 4) | (h[:, :, 3] << 6)
    ).flatten(1)
    out = torch.cat(
        [low, high, sub.byte().view(-1, 16), d.half().view(torch.uint8).reshape(-1, 2)],
        1,
    )
    return out.view(len(q), -1)


def q6(x, importance=None):
    # Token lookup has no dense input activation to use for feedback.
    q, step, offset, d = fit6(x, importance)
    return pack6(q, step, d), (q * step - offset).half().view_as(x)


def fit8(x, importance, groups=1):
    # Q8_0: one FP16 scale per 32 signed codes. Score the stored scale, not
    # the ideal FP32 least-squares optimum. The first trial is max-abs / 127.
    w = x.float().reshape(len(x), -1, groups, 32)
    h = importance.reshape(1, -1, groups, 32)
    h = h / h.mean(-1, keepdim=True).clamp_min(1e-12)
    unit = (w.abs().amax(-1, True) / 127).clamp_min_(2**-24)
    best = torch.full_like(unit, torch.inf)
    scale = unit
    for factor in (1.0, 0.995, 1.005, 1.015):
        s = unit * factor
        for _ in range(3):
            s = s.half().clamp_min_(2**-24).float()
            q = (w / s).round().clamp_(-127, 127)
            loss = (((q * s).half().float() - w).square() * h).sum(-1, True)
            scale = torch.where(loss < best, s, scale)
            best = torch.minimum(best, loss)
            s = (q * w * h).sum(-1, True) / (q.square() * h).sum(-1, True).clamp_min(1e-12)
    return (w / scale).round().clamp_(-127, 127), scale, torch.zeros_like(scale)


def pack8(q, scale):
    d = scale.half().contiguous().view(torch.uint8).reshape(-1, 2)
    codes = q.to(torch.int8).view(torch.uint8).reshape(-1, 32)
    return torch.cat((d, codes), 1).view(len(q), -1)


def q8(x, importance):
    q, scale, _ = fit8(x, importance)
    return pack8(q, scale), (q * scale).half().view_as(x)


def ordered_quant(w, h, args, order, refit):
    # Reorder whole GGUF superblocks, then undo the permutation on both
    # the serialized bytes and the reconstructed values before scoring.
    n = w.shape[1] // 256
    cols = (order[:, None] * 256 + torch.arange(256, device=w.device)).flatten()
    wp = w.index_select(1, cols)
    hp = h.index_select(0, cols).index_select(1, cols)
    code, y = quant(wp, hp, args, True, refit)
    undo = order.argsort()
    return tuple(t.view(len(w), n, -1).index_select(1, undo).view_as(t) for t in (code, y))


def mix_blocks(w, h, packed, selected, candidates):
    # One coordinate pass over independently decodable superblocks. Recompute
    # the gradient after each choice so cross-block terms stay in the objective.
    err = selected.float() - w
    n = w.shape[1] // 256
    stride = packed.shape[1] // n
    result = packed.clone()
    approx = selected.clone()
    for i in range(n):
        s = slice(256 * i, 256 * (i + 1))
        dest = slice(stride * i, stride * (i + 1))
        grad = err @ h[:, s]
        best = w.new_zeros((len(w), 1))
        current = approx[:, s]
        for code, y in candidates:
            delta = y[:, s].float() - approx[:, s].float()
            change = (delta * (2 * grad + delta @ h[s, s])).sum(1, True)
            take = change < best
            result[:, dest] = torch.where(take, code[:, dest], result[:, dest])
            current = torch.where(take, y[:, s], current)
            best = torch.minimum(best, change)
        approx[:, s] = current
        err[:, s] = current.float() - w[:, s]
    return result, approx


def encode(w, h, args, *, refit=False, diagnostics=None, decoded=None):
    # Each row is independent. Score decoded rows on the same regularized Gram matrix.
    h_reg = h / h.diag().mean().clamp_min(1e-12)
    h_reg.diagonal().add_(args.damp)

    def loss(y):
        e = y.float() - w
        return ((e @ h_reg) * e).sum(1, True)

    direct, yd = quant(w, h, args, False, refit)
    plain = loss(yd)
    forward, y = quant(w, h, args, True, refit)
    score = loss(y)
    take = score < plain
    packed = torch.where(take, forward, direct)
    mix = getattr(args, "block_mix", False)
    if mix:
        candidates = [(direct, yd), (forward, y)]
    if decoded is not None or mix:
        selected = torch.where(take, y, yd)
    error = torch.minimum(plain, score)
    n = w.shape[1] // 256
    orders = []
    if getattr(args, "reverse_feedback", False):
        orders.append((2, torch.arange(n - 1, -1, -1, device=w.device)))
    if getattr(args, "energy_order", False):
        power = h.diagonal().reshape(n, 256).sum(1)
        desc = power.argsort(descending=True, stable=True)
        orders.append((3, desc))
        if args.energy_order != "high":
            orders.append((4, desc.flip(0)))
    winner = take.to(torch.int8)
    for index, order in orders:
        code, yr = ordered_quant(w, h, args, order, refit)
        trial = loss(yr)
        use = trial < error
        winner = torch.where(use, index, winner)
        packed = torch.where(use, code, packed)
        error = torch.minimum(error, trial)
        if mix:
            candidates.append((code, yr))
        if decoded is not None or mix:
            selected = torch.where(use, yr, selected)
    row_error = error
    if mix:
        combined, ym = mix_blocks(w, h_reg, packed, selected, candidates)
        trial = loss(ym)
        use = trial < error
        packed = torch.where(use, combined, packed)
        selected = torch.where(use, ym, selected)
        error = torch.minimum(error, trial)
    if decoded is not None:
        decoded.append(selected)
    if diagnostics is not None:
        diagnostics.append(torch.stack((
            ((plain < score) & (winner == 0)).sum(), (winner == 1).sum(),
            (winner == 2).sum(), (winner == 3).sum(), (winner == 4).sum(),
            score.sum(), torch.minimum(plain, score).sum(), row_error.sum(),
            (error < row_error).sum(), error.sum(),
        )))
    return packed.cpu().numpy()


def joint_scale(w, h, args, *, projection=False, shared=()):
    # Probe each scale with the actual serializer, not an idealized bit budget.
    # One independent choice per 256 channels sharing GGUF multipliers.
    def centered(v):
        t = v.clamp_min(1e-15).log2().view(-1, 256)
        return (t - t.mean(1, True)).flatten()

    def cost(s, w, h, blocks):
        weight = w * s
        metric = h / s[:, None] / s if projection else h / (s[:, None] * s[None, :])
        _, y = quant(weight, metric, args, True)
        e = (y.float() / s - w).view(len(w), -1, 256).transpose(0, 1)
        return ((e @ blocks) * e).sum((1, 2))

    sources = []
    for weight, gram in ((w, h), *shared):
        n = len(gram) // 256
        blocks = gram.view(n, 256, n, 256).diagonal(dim1=0, dim2=2).movedim(-1, 0).contiguous()
        sources.append((weight, gram, blocks))
    act = torch.stack([centered(g.diag().sqrt()) for _, g, _ in sources]).mean(0)
    amp = torch.stack([centered(a.square().mean(0).sqrt()) for a, _, _ in sources]).mean(0)
    best = torch.ones_like(act)
    baseline = [cost(best, *src) for src in sources]
    # A single ln1 scale must serve all three projections. Give each the
    # same total weight, irrespective of its output units.
    norms = [v.sum().clamp_min(1e-20) for v in baseline]
    initial = loss = sum(v / n for v, n in zip(baseline, norms)) if shared else baseline[0]
    amounts = (0.25, 0.5) if projection else (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 1.0)
    bound = 2 if projection else 4
    for direction in (act, act - amp, -amp):
        for amount in amounts:
            exp = (direction * amount).clamp(-bound, bound)
            choices = (exp.exp2(),) if projection else (exp.exp2(), exp.round().exp2())
            for s in choices:
                val = (sum(cost(s, *src) / norm for src, norm in zip(sources, norms))
                       if shared else cost(s, *sources[0]))
                best = torch.where((val < loss).repeat_interleave(256), s, best)
                loss = torch.minimum(loss, val)
    if not projection:
        print(f"Head scale fit: {float(loss.sum() / initial.sum()):.4f} block error ratio", flush=True)
    return best


def rescale_rkv(z, h, scale):
    for name in ("ln1.weight", "ln1.bias"):
        z[name] = (z[name] / scale).to(z[name].dtype)
    for role in INPUTS[:3]:
        z[role + ".weight"] = z[role + ".weight"] * scale
        h[role] = h[role] / scale[:, None] / scale
    # These low-rank branches use x @ w1, unlike F.linear for R/K/V.
    for letter in "wavg":
        name = "att." + letter + "1"
        z[name] = (z[name] * scale[:, None]).to(z[name].dtype)


def rescale_hidden(z, h, scale):
    # ReLU²(x / sqrt(s)) = ReLU²(x) / s. Key input statistics are unchanged.
    z["ffn.key.weight"] = z["ffn.key.weight"] / scale.sqrt()[:, None]
    z["ffn.value.weight"] = z["ffn.value.weight"] * scale
    h["ffn.value"] = h["ffn.value"] / scale[:, None] / scale


def rescale_projection(z, h, role, scale):
    # g2 feeds a channelwise product after GroupNorm. Both ln2 affine terms
    # feed the same linear token shift, including the previous token.
    names = {"att.output": ("att.g2",), "ffn.key": ("ln2.weight", "ln2.bias")}[role]
    z[role + ".weight"] = z[role + ".weight"] * scale
    h[role] = h[role] / scale[:, None] / scale
    for name in names:
        z[name] = (z[name] / scale).to(z[name].dtype)


def writer_for(args, path, w, layers, table):
    c = w["emb.weight"].shape[1]
    writer = gguf.GGUFWriter(path, "rwkv7")
    writer.add_type("model")
    writer.add_name(args.checkpoint.name)
    match = re.search(r"ctx(\d+)", args.checkpoint.name)
    writer.add_context_length(args.context or (int(match[1]) if match else 65536))
    writer.add_embedding_length(c)
    writer.add_block_count(layers)
    writer.add_feed_forward_length(w["blocks.0.ffn.key.weight"].shape[0])
    writer.add_head_count(0)
    writer.add_float32("rwkv7.attention.layer_norm_epsilon", 1e-5)
    writer.add_uint32("rwkv7.wkv.head_size", 64)
    for key, role in zip("wavg", ("decay", "iclr", "value_residual_mix", "gate")):
        block = 1 if key == "v" else 0
        writer.add_uint32(
            f"rwkv7.attention.{role}_lora_rank",
            w[f"blocks.{block}.att.{key}1"].shape[1],
        )
    writer.add_quantization_version(2)
    writer.add_file_type(FORMATS[args.bits][1])
    tokens = ["<s>"] + [f"[PAD{i}]" for i in range(1, 65536)]
    types = [3] + [5] * 65535
    for token, index in table.items():
        tokens[index] = repr(token)[2:-1]
        types[index] = 1
    writer.add_tokenizer_model("rwkv")
    writer.add_token_list(tokens)
    writer.add_token_types(types)
    writer.add_bos_token_id(0)
    writer.add_eos_token_id(0)
    if args.chat_template:
        writer.add_chat_template(args.chat_template.read_text(encoding="utf8"))
    return writer


def small_tensors(z):
    for src, dst in (
        ("ln1", "attn_norm"),
        ("ln2", "attn_norm_2"),
        ("att.ln_x", "time_mix_ln"),
    ):
        for k in ("weight", "bias"):
            yield dst + "." + k, z[src + "." + k].float()
    yield "channel_mix_lerp_k.weight", z["ffn.x_k"].float()
    yield (
        "time_mix_lerp_fused.weight",
        torch.stack([z["att.x_" + s] for s in "rwkvag"]).view(6, 1, 1, -1).float(),
    )
    for k in ("r_k", "k_k", "k_a", "w0", "a0", "v0"):
        yield "time_mix_" + k + ".weight", z["att." + k].flatten().float()
    for letter in "wavg":
        for n in "12":
            key = letter + n
            x = z["att." + key].T
            yield (
                "time_mix_" + key + ".weight",
                x.float() if letter == "w" else x.half(),
            )


def weight_rows(w, p, tile):
    for r in w.split(tile):
        yield r.cuda().float().index_select(1, p)


def encode_embedding(w, p, tile, codec=q6, *, student=None, ids=None):
    g, b = (w["blocks.0.ln0." + k].cuda().float()[p] for k in ("weight", "bias"))
    gamma, beta = g.clone(), b.clone()
    emb = w["emb.weight"]
    # A nearly constant normalized channel with a large affine gain amplifies
    # tiny quantization errors. Estimate its distribution across the whole vocabulary.
    cols = (gamma.abs() > 50 * gamma.abs().median()).nonzero().flatten()
    if cols.numel():
        z = torch.cat(
            [
                F.layer_norm(t, (len(p),)).index_select(1, cols)
                for t in weight_rows(emb, p, tile)
            ]
        )
        std, mean = torch.std_mean(z, 0)
        keep = std < 0.125
        cols, std, mean = cols[keep], std[keep].clamp_min(0.001), mean[keep]
    if cols.numel():
        beta[cols] += gamma[cols] * mean
        gamma[cols] *= std
    # First fit codes under a diagonal approximation to the ln0 metric.
    # The floor limits tradeoffs against channels with a small affine gain.
    importance = gamma.square()
    importance += importance.mean().clamp_min(1e-12)
    parts = []
    moments = torch.zeros(4, len(p), device=p.device, dtype=torch.float64)
    decoded = torch.empty(emb.shape, device=p.device, dtype=torch.float16)

    def norm(x, a, bias):
        return F.layer_norm(x.half(), (len(p),), a.half(), bias.half()).float()

    start = 0
    for x in weight_rows(emb, p, tile):
        y = norm(x, g, b)
        if cols.numel():
            # Map z -> (z-mean)/std, compensating in ln0 above. This is
            # approximate because changing a few entries also changes row moments.
            v = (x.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
            r = F.layer_norm(x, (len(p),)).index_select(1, cols)
            x[:, cols] += ((r - mean) / std - r) * v
        packed, approx = codec(x, importance)
        parts.append(packed.cpu().numpy())
        decoded[start : start + len(x)] = approx
        start += len(x)
        z = F.layer_norm(approx.float(), (len(p),))
        for dest, term in zip(moments, (z, y, z.square(), z * y)):
            dest.add_(term.sum(0))

    # Regress the original FP16 outputs on the decoded, normalized embeddings.
    # Each entry in the vocabulary is observed once, without calibration tokens.
    mz, my, zz, zy = moments / len(emb)
    slope = (zy - mz * my) / (zz - mz.square()).clamp_min(1e-12)
    intercept = my - slope * mz
    slope, intercept = slope.half().float(), intercept.half().float()
    # Accept per channel only after rounding the parameters AND the output.
    losses = torch.zeros(2, len(p), device=p.device, dtype=torch.float64)
    for x, approx in zip(weight_rows(emb, p, tile), decoded.split(tile)):
        y = norm(x, g, b)
        losses[0] += (norm(approx, gamma, beta) - y).square().sum(0)
        losses[1] += (norm(approx, slope, intercept) - y).square().sum(0)
    take = losses[1] < losses[0]
    gamma = torch.where(take, slope, gamma)
    beta = torch.where(take, intercept, beta)
    if student is not None:
        student.copy_(norm(decoded[ids], gamma, beta))
    stats = {
        "embedding_rescaled_channels": cols.numel(),
        "embedding_refit_channels": int(take.sum()),
        "embedding_ln0_sse_ratio": float(
            losses.amin(0).sum() / losses[0].sum().clamp_min(1e-30)
        ),
    }
    return np.concatenate(parts), gamma, beta, stats


def validate(w):
    v, c = w["emb.weight"].shape
    layers = 1 + max(int(k.split(".")[1]) for k in w if k.startswith("blocks."))
    if v != 65536 or c % 256 or layers < 2 or w["head.weight"].shape != (v, c):
        raise ValueError(
            "Requires RWKV-7 World with 65536 vocabulary and width divisible by 256"
        )
    hidden = w["blocks.0.ffn.key.weight"].shape[0]
    if hidden % 256:
        raise ValueError("FFN intermediate width must be divisible by 256")
    for i in range(layers):
        prefix = f"blocks.{i}."
        if w[prefix + "att.r_k"].shape != (c // 64, 64):
            raise ValueError(f"Expected 64-wide RWKV-7 heads in layer {i}")
        for r in ROLES:
            expected = (
                (hidden, c)
                if r == "ffn.key"
                else (c, hidden)
                if r == "ffn.value"
                else (c, c)
            )
            if w[prefix + r + ".weight"].shape != expected:
                raise ValueError(f"Unexpected shape: {prefix + r}")
    return layers, c


def layer_weights(w, i):
    prefix = f"blocks.{i}."
    z = {
        k[len(prefix) :]: t.squeeze().cuda().half()
        for k, t in w.items()
        if k.startswith(prefix)
    }
    if i == 0:
        # The first layer supplies v_first; its own v-residual branch is unused.
        for n in "012":
            z["att.v" + n] = z["att.a" + n]
    return z


def ffn_order(value, gram):
    # Keep channels with similar outlier magnitude in the same quantization group.
    return value.float().abs().topk(16, 0).values.square().mean(0).argsort(stable=True)


def rescale_ffn(z, h, mode):
    # ReLU(s*x)^2 = s^2*ReLU(x)^2 for positive s. Center within
    # each 32-column group of the value matrix; preserve its Gram metric.
    value = z["ffn.value.weight"].float()
    gram = h["ffn.value"]
    peak = value.abs().amax(0).clamp_min(1e-12).log()
    if mode == "balance":
        power = gram.diagonal().clamp_min(1e-20).log()
        peak = (peak - 0.5 * power) * 0.5
    grouped = peak.view(-1, 32)
    s = ((grouped - grouped.mean(1, True)) * 0.5).exp().flatten().clamp_(0.5, 2.)
    s2 = s.square()
    z["ffn.key.weight"] = z["ffn.key.weight"].float() * s[:, None]
    z["ffn.value.weight"] = value / s2
    h["ffn.value"] = gram * s2[:, None] * s2
    return s


def corrected_weight(w, h, cross, damp, amount):
    # Fit (W + delta) Xs to W Xt with a ridge penalty on delta.
    # cross = E[(Xt - Xs) Xs^T], h = E[Xs Xs^T].
    system = h.clone()
    system.diagonal().add_(damp * h.diagonal().mean().clamp_min(1e-12))
    rhs = w.float() @ cross
    delta = torch.cholesky_solve(rhs.T, torch.linalg.cholesky(system)).T
    return torch.add(w.float(), delta, alpha=amount)


def compensated_layer(x, first, student_input, student_first, z, i, args, lengths, replay):
    # Preview with the actual quantized prefix, but the current layer still
    # floating point. Only the final decoded replay advances the student.
    batches = {r: [] for r in ROLES}

    def capture(role, inp):
        batches[role].append(inp)

    calibration_layer(x, first, z, i, args.chunk, lengths, capture)
    for role in replay:
        if args.intra_layer != "gram":
            replay[role] = (z[role + ".weight"], batches[role].copy())
    for parts in batches.values():
        parts.reverse()
    grams, cross = {}, {}

    def align(role, inp):
        teacher = batches[role].pop()
        if teacher.shape != inp.shape:
            raise ValueError("Misaligned calibration batches")
        a = inp.float()
        diff = teacher.float() - a
        if role not in grams:
            grams[role] = a.T @ a
            cross[role] = diff.T @ a
        else:
            grams[role].addmm_(a.T, a)
            cross[role].addmm_(diff.T, a)

    calibration_layer(student_input, student_first, z, i, args.chunk, lengths, align)
    assert not any(batches.values())
    for role in ROLES:
        k = role + ".weight"
        z[k] = corrected_weight(z[k], grams[role], cross.pop(role),
                                args.damp, args.activation_correction)
        grams[role].div_(len(x))
    return grams


def refit_output(role, matrix, target, student, first, z, i, args, lengths, p, idx):
    # The upstream matrices in z are now decoded GGUF weights. The teacher
    # still has its original residual and FFN channel order.
    gram = cross = None
    samples = 0

    def collect(name, inp):
        nonlocal gram, cross, samples
        if name != role:
            return
        a = inp.float()
        samples += len(a)
        if gram is None:
            gram = a.T @ a
        else:
            gram.addmm_(a.T, a)
        if target is None:
            return
        teacher = next(parts)
        if role == "ffn.value":
            teacher = teacher.index_select(1, idx)
        if teacher.shape != a.shape:
            raise ValueError("Misaligned intra-layer calibration batches")
        diff = teacher.float() - a
        if cross is None:
            cross = diff.T @ a
        else:
            cross.addmm_(diff.T, a)

    if target is not None:
        original, batches = target
        parts = iter(batches)
    # In layer zero v_first is written in-place. Only the final replay may
    # change the persistent student stream.
    calibration_layer(student.clone(), torch.empty_like(first) if i == 0 else first,
                      z, i, args.chunk, lengths, collect, stop_before=role)
    if samples != len(student):
        raise ValueError("Incomplete intra-layer replay")
    if target is not None:
        assert next(parts, None) is None
        original = original.index_select(0, p)
        if role == "ffn.value":
            original = original.index_select(1, idx)
        # Replace the prefix-only fit; adding both would compensate twice.
        matrix = corrected_weight(original, gram, cross, args.damp, args.activation_correction)
    return matrix, gram.div_(samples)


def probe_positions(lengths):
    # Take complete prefixes, never a middle excerpt with an incorrect zero state.
    count = min(16, len(lengths))
    selected = np.linspace(0, len(lengths) - 1, count).round().astype(int)
    offsets = np.cumsum([0, *lengths[:-1]])
    sizes = [min(256, lengths[j]) for j in selected]
    ids = torch.cat([torch.arange(offsets[j], offsets[j] + n) for j, n in zip(selected, sizes)])
    return ids, sizes


def pack_matrix(matrix, gram, args, diagnostics, decode):
    if not torch.isfinite(gram.diagonal()).all():
        raise ValueError("Non-finite calibration values")
    parts = []
    decoded = [] if decode else None
    for row in matrix.split(args.tile):
        if args.body_dual:
            parts.append(encode(row.float(), gram, args, refit=args.refit_scales,
                                diagnostics=diagnostics, decoded=decoded))
        else:
            packed, _ = quant(row.float(), gram, args, True, args.refit_scales)
            parts.append(packed.cpu().numpy())
    return np.concatenate(parts), torch.cat(decoded) if decode else None


def sort_hidden(z, h):
    # A paired hidden permutation commutes with the ReLU-squared activation.
    idx = ffn_order(z["ffn.value.weight"], h["ffn.value"])
    z["ffn.key.weight"] = z["ffn.key.weight"].index_select(0, idx)
    z["ffn.value.weight"] = z["ffn.value.weight"].index_select(1, idx)
    h["ffn.value"] = h["ffn.value"].index_select(0, idx).index_select(1, idx)
    return idx


# Bits: 1 = g2, 2 = ln2, 4 = ln1, 8 = hidden. FFN key sees both
# hidden row scaling and ln2 column scaling. Only 14 encodes for 16 blocks.
SCALE_BITS = {"att.output": 1, "ffn.key": 2}
DEPENDENCY = dict.fromkeys(INPUTS[:3], 4) | {"att.output": 1, "ffn.key": 10, "ffn.value": 8}


def scale_choices(z, h, args):
    r, k, v = [(z[role + ".weight"].float(), h[role]) for role in INPUTS[:3]]
    rkv = joint_scale(*r, args, projection=True, shared=(k, v))
    del r, k, v
    scales = {role: joint_scale(z[role + ".weight"].float(), h[role], args, projection=True)
              for role in ("att.output", "ffn.key")}
    sort_hidden(z, h)
    hidden = joint_scale(z["ffn.value.weight"].float(), h["ffn.value"], args, projection=True)
    small = {}
    cache = {}
    for mask in (0, 1, 2, 4, 8, 10):
        weights, grams = z.copy(), h.copy()
        if mask & 4:
            rescale_rkv(weights, grams, rkv)
        for role, scale in scales.items():
            if mask & SCALE_BITS[role]:
                rescale_projection(weights, grams, role, scale)
        if mask & 8:
            rescale_hidden(weights, grams, hidden)
        if mask in (1, 2, 4):
            small[mask] = {key: value for key, value in weights.items()
                           if value is not z[key] and key not in {r + ".weight" for r in ROLES}}
        for role, bits in DEPENDENCY.items():
            if (mask & bits) == mask:
                diag = []
                packed, decoded = pack_matrix(weights[role + ".weight"], grams[role], args, diag, True)
                cache[role, mask] = packed, decoded, diag
    return small, cache


def decoded_choice(z, small, cache, mask):
    weights = z.copy()
    for bit, changed in small.items():
        if mask & bit:
            weights.update(changed)
    for role in ROLES:
        weights[role + ".weight"] = cache[role, mask & DEPENDENCY[role]][1]
    return weights


def choose_scale(z, small, cache, i, args, student, first, target, lengths):
    # The next pre-norm (or ln_out) sees the residual modulo offset and scale.
    def normalized(x):
        return F.layer_norm(x.float(), (x.shape[1],))

    target = normalized(target)
    errors = []
    for mask in range(16):
        weights = decoded_choice(z, small, cache, mask)
        trial = student.clone()
        calibration_layer(trial, torch.empty_like(first) if i == 0 else first, weights, i,
                          args.chunk, lengths, lambda role, inp: None)
        errors.append((normalized(trial) - target).square().mean())
    errors = torch.stack(errors)
    if not torch.isfinite(errors).all():
        raise ValueError(f"Non-finite scaling candidate at layer {i}")
    return int(errors.argmin()), errors.tolist()


def final_kl(teacher, student, head, decoded_head, lengths, batch=256):
    """Teacher-to-student KL in nats. Both residuals already include their own ln_out."""
    if sum(lengths) != len(teacher) or student.shape != teacher.shape:
        raise ValueError("Misaligned final calibration streams")
    values = []
    for a, b in zip(teacher.split(batch), student.split(batch)):
        p = F.log_softmax(F.linear(a, head).float(), dim=-1)
        q = F.log_softmax(F.linear(b, decoded_head).float(), dim=-1)
        values.append((p.exp() * (p - q)).sum(-1))
    kl = torch.cat(values).cpu().double()
    if not torch.isfinite(kl).all():
        raise ValueError("Non-finite final KL")
    # Every position, including the last, has a next-token distribution.
    rows = kl.split(lengths)
    tails = [r[256:] for r in rows if len(r) > 256]
    return dict(nats_per_token=kl.mean().item(),
                tail_nats_per_token=torch.cat(tails).mean().item() if tails else None,
                tail_tokens=sum(map(len, tails)),
                per_sequence=[dict(prefix=r[:256].sum().item(), tail=r[256:].sum().item())
                              for r in rows])


def build(args, path, stats):
    start = time.perf_counter()
    args._fit_block = make_block_fitter() if args.fit_graph else fit
    w = torch.load(args.checkpoint, weights_only=True, mmap=True, map_location="cpu")
    layers, c = validate(w)
    table = vocabulary(args.vocab)
    rows = sequences(args, table)
    lengths = list(map(len, rows))
    ids = torch.cat(rows)
    stats.update(
        calibration_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
        tokens=len(ids),
        sequence_lengths=lengths,
        calibration_bos=not args.no_bos,
        preset=args.preset,
        body_dual=args.body_dual,
        fit_graph=args.fit_graph,
        group_weight=args.group_weight,
        reverse_feedback=args.reverse_feedback,
        energy_order=args.energy_order,
        block_mix=args.block_mix,
        ffn_scale=args.ffn_scale,
        activation_correction=args.activation_correction,
        intra_layer=args.intra_layer,
        projection_scale=args.projection_scale,
        rkv_scale=args.rkv_scale,
        auto_scale=args.auto_scale,
        search_min=args.search_min,
        search_q6=args.search_q6,
        feedback_span=args.feedback_span,
        unique_tokens=len(ids.unique()),
        damp=args.damp,
        steps=args.steps,
        layers=layers,
        width=c,
        bits=args.bits,
    )
    writer = writer_for(args, path, w, layers, table)
    kind = FORMATS[args.bits][0]
    emb_kind, codec = (Q.Q8_0, q8) if args.bits == 8 else (Q.Q6_K, q6)

    def put(name, t, dtype=None):
        data = t.contiguous().cpu().numpy() if torch.is_tensor(t) else t
        writer.add_tensor(name, data, raw_dtype=dtype)

    def norm(x, name):
        weight, bias = (w[name + "." + k].cuda().half() for k in ("weight", "bias"))
        return F.layer_norm(x, (c,), weight, bias)

    def seconds():
        torch.cuda.synchronize()
        return time.perf_counter()

    ids = ids.cuda()
    p = order(w, layers)
    x = norm(w["emb.weight"].cuda().half()[ids], "blocks.0.ln0")
    first = torch.empty_like(x)
    setup = seconds()
    stats["setup_s"] = setup - start
    print(
        f"RWKV-7: {layers} layers, width {c}, {len(ids)} positions, {kind.name} incl. output",
        flush=True,
    )
    student = None
    if args.activation_correction is not None:
        student = torch.empty_like(x)
        student_first = torch.empty_like(first)
        undo = p.argsort()
    emb, gamma, beta, emb_stats = encode_embedding(w, p, args.tile, codec, student=student, ids=ids)
    stats.update(emb_stats)
    put("token_embd_norm.weight", gamma)
    put("token_embd_norm.bias", beta)
    put("token_embd.weight", emb, emb_kind)
    t = seconds()
    stats["embedding_s"] = t - setup
    prefill = body = 0.0
    dual_stats = []
    if args.auto_scale:
        positions, sizes = probe_positions(lengths)
        positions = positions.cuda()
        stats.update(probe_lengths=sizes, scale_choices=[])
    for i in range(layers):
        z = layer_weights(w, i)
        replay = {}
        if args.intra_layer in ("attention", "both", "gram"):
            replay["att.output"] = None
        if args.intra_layer in ("ffn", "both", "gram"):
            replay["ffn.value"] = None
        if student is None:
            h = calibration_layer(x, first, z, i, args.chunk, lengths)
        else:
            h = compensated_layer(x, first, student.index_select(1, undo), student_first,
                                  z, i, args, lengths, replay)
        pivot = seconds()
        prefill += pivot - t
        permute(z, h, p)
        if args.rkv_scale:
            r, k, v = [(z[role + ".weight"].float(), h[role]) for role in INPUTS[:3]]
            scale = joint_scale(*r, args, projection=True, shared=(k, v))
            rescale_rkv(z, h, scale)
            del r, k, v
        if args.projection_scale:
            for role in ("att.output", "ffn.key"):
                scale = joint_scale(z[role + ".weight"].float(), h[role], args, projection=True)
                rescale_projection(z, h, role, scale)
        if args.auto_scale:
            small, cache = scale_choices(z, h, args)
            mask, errors = choose_scale(
                z, small, cache, i, args, student[positions], student_first[positions],
                x.index_select(0, positions).index_select(1, p), sizes)
            stats["scale_choices"].append(dict(mask=mask, errors=errors))
            z = decoded_choice(z, small, cache, mask)
            del small
        else:
            idx = sort_hidden(z, h)
        if args.ffn_scale == "search":
            scale = joint_scale(z["ffn.value.weight"].float(), h["ffn.value"], args, projection=True)
            rescale_hidden(z, h, scale)
        elif args.ffn_scale:
            rescale_ffn(z, h, args.ffn_scale)
        prefix = f"blk.{i}."
        for k, v in small_tensors(z):
            put(prefix + k, v)
        for role in ROLES:
            name = role.replace("att.", "time_mix_").replace("ffn.", "channel_mix_")
            if args.auto_scale:
                packed, selected_weight, diag = cache[role, mask & DEPENDENCY[role]]
                assert selected_weight is z[role + ".weight"]
                put(prefix + name + ".weight", packed, kind)
                dual_stats.extend(diag)
                continue
            matrix = z.pop(role + ".weight")
            gram = h.pop(role)
            if role in replay:
                matrix, gram = refit_output(role, matrix, replay.pop(role), student, student_first,
                                            z, i, args, lengths, p, idx)
            packed, decoded = pack_matrix(matrix, gram, args, dual_stats, student is not None)
            put(prefix + name + ".weight", packed, kind)
            if decoded is not None:
                z[role + ".weight"] = decoded
            del gram, matrix, decoded
        if args.auto_scale:
            del cache, selected_weight
        if student is not None:
            calibration_layer(student, student_first, z, i, args.chunk, lengths,
                              lambda role, inp: None)
            if not torch.isfinite(student).all():
                raise ValueError(f"Nonfinite decoded replay at layer {i}")
        del z, h
        t = seconds()
        body += t - pivot
        if (i + 1) % 4 == 0 or i + 1 == layers:
            print(
                f"layers {i + 1}/{layers}: calibration {prefill:.2f}s, packing {body:.2f}s",
                flush=True,
            )
    stats.update(prefill_s=prefill, body_s=body, refit_scales=args.refit_scales)
    if dual_stats:
        plain, feedback_wins, reverse, high, low, base, dual, row, mixed, chosen = (
            torch.stack(dual_stats).double().sum(0).tolist()
        )
        stats.update(body_plain_wins=int(plain), body_feedback_wins=int(feedback_wins),
                     body_mixed_rows=int(mixed), body_mix_ratio=chosen / max(row, 1e-30),
                     body_high_first_wins=int(high), body_low_first_wins=int(low),
                     body_reverse_wins=int(reverse), body_vs_dual=chosen / max(dual, 1e-30),
                     body_error_ratio=chosen / max(base, 1e-30))
    del first
    x = norm(x, "ln_out")
    if args.measure_kl:
        teacher = x
    x = x.index_select(1, p)
    h = torch.zeros(c, c, device="cuda")
    for a in x.split(args.chunk):
        y = a.float()
        h.addmm_(y.T, y)
    h /= len(x)
    if not torch.isfinite(h).all():
        raise ValueError("Non-finite head covariance")
    head = w["head.weight"]
    s = joint_scale(head[::32].cuda().float().index_select(1, p), h, args)
    h = h / (s[:, None] * s[None, :])
    affine = [w["ln_out." + suffix].cuda().float()[p] / s for suffix in ("weight", "bias")]
    for suffix, param in zip(("weight", "bias"), affine):
        put("output_norm." + suffix, param)
    decoded_head = [] if args.measure_kl else None
    put(
        "output.weight",
        np.concatenate(
            [encode(row * s, h, args, decoded=decoded_head) for row in weight_rows(head, p, args.tile)]
        ),
        kind,
    )
    t2 = seconds()
    stats["head_s"] = t2 - t
    if args.measure_kl:
        student = F.layer_norm(student, (c,), affine[0].half(), affine[1].half())
        stats["final_kl"] = final_kl(teacher, student, head.cuda().half(), torch.cat(decoded_head), lengths)
        del teacher, student, decoded_head
        stats["kl_s"] = seconds() - t2
        t2 = seconds()
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
    g = gguf.GGUFReader(path)
    names = {t.name: t for t in g.tensors}
    if (len(names) != 6 + 28 * layers or names["output.weight"].tensor_type != kind
            or names["token_embd.weight"].tensor_type != emb_kind):
        raise RuntimeError("GGUF verification failed")
    for tensor in g.tensors:
        if tensor.tensor_type in (Q.F32, Q.F16) and not np.isfinite(tensor.data).all():
            raise ValueError(f"Nonfinite tensor: {tensor.name}")
    stats["write_check_s"] = seconds() - t2


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument(
        "--bits",
        type=int,
        choices=tuple(FORMATS),
        default=4,
        help="Body and head: Q4_K, Q5_K, Q6_K or Q8_0. Embedding: Q6_K except Q8_0 at 8 bits.",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        help="Override the default rwkv_vocab_v20230424.txt lookup: working directory, cache, download",
    )
    parser.add_argument(
        "--chat-template", type=Path, help="Optional Jinja template (base model: omit)"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--preset",
        choices=tuple(PRESETS),
        help="tools (default): 89 texts, including 4 extra tool dialogues; symbols: 85; pretrain: 77",
    )
    group.add_argument(
        "--calibration",
        type=Path,
        nargs="+",
        help="Concatenate UTF-8 files into a single sequence",
    )
    group.add_argument(
        "--tokens",
        type=Path,
        help=".pt tensor [T], [B,T] or list of independent rows, each starting with 0",
    )
    parser.add_argument(
        "--append-calibration", type=Path,
        help="Append a UTF-8 file to the preset as independent 65536-position rows (one initial BOS per file)",
    )
    parser.add_argument(
        "--length",
        type=int,
        help="Calibration positions before removing BOS tokens",
    )
    parser.add_argument(
        "--no-bos",
        action="store_true",
        help="Remove one initial BOS per input sequence",
    )
    parser.add_argument(
        "--context",
        type=int,
        help="GGUF context length (default: parse ctxNNN from filename or 65536)",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=4096,
        help="Streaming prefill chunk size, preserves state",
    )
    parser.add_argument(
        "--tile",
        type=int,
        default=2048,
        help="Rows per quantization tile; reduce for smaller GPUs",
    )
    parser.add_argument(
        "--steps", type=int, default=20, help="Coordinate refinement iterations"
    )
    parser.add_argument(
        "--fit-graph", action=argparse.BooleanOptionalAction, default=True,
        help="Replay 256-column fits with CUDA Graphs (default: enabled)",
    )
    parser.add_argument(
        "--body-dual", action=argparse.BooleanOptionalAction, default=True,
        help="Compare direct and feedback quantization per body row (default: enabled)",
    )
    correction = parser.add_mutually_exclusive_group()
    correction.add_argument(
        "--activation-correction", type=float, default=argparse.SUPPRESS,
        help="Fit to decoded prefix activations with a fraction in [0,1] (default: 0.125)",
    )
    correction.add_argument(
        "--no-activation-correction", dest="activation_correction", action="store_const",
        const=None, default=argparse.SUPPRESS, help="Disable decoded prefix replay and correction",
    )
    parser.add_argument(
        "--measure-kl", action="store_true",
        help="Report final teacher-to-quantized KL on calibration sequences (requires prefix replay)",
    )
    parser.add_argument(
        "--auto-scale", action="store_true",
        help="Select among 16 scale combinations per layer using decoded residual replay",
    )
    parser.add_argument(
        "--rkv-scale", action="store_true",
        help="Share one equivalent ln1 scale across R, K, V and all low-rank branches",
    )
    parser.add_argument(
        "--projection-scale", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
        help="Scale attention output and FFN key (default: enabled except with --auto-scale, "
             "active --intra-layer or --no-body-dual)",
    )
    parser.add_argument(
        "--intra-layer", choices=("off", "attention", "ffn", "both", "gram"), default="off",
        help="Experimental: refit output projections after decoding upstream weights; gram only updates the metric",
    )
    parser.add_argument(
        "--ffn-scale", choices=("weight", "balance", "search"),
        help="Rescale FFN hidden channels by a heuristic or search using decoded value weights",
    )
    parser.add_argument(
        "--block-mix", action="store_true",
        help="Improve the best row by swapping whole GGUF superblocks between candidates",
    )
    energy = parser.add_mutually_exclusive_group()
    energy.add_argument(
        "--energy-order", action="store_const", const="both", default=argparse.SUPPRESS,
        help="Try both descending and ascending activation energy orders of 256-column blocks",
    )
    energy.add_argument(
        "--high-first", dest="energy_order", action="store_const", const="high", default=argparse.SUPPRESS,
        help="Also try descending activation energy order (default)",
    )
    energy.add_argument(
        "--no-high-first", dest="energy_order", action="store_const", const=None, default=argparse.SUPPRESS,
        help="Disable energy-ordered feedback",
    )
    parser.add_argument(
        "--reverse-feedback", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
        help="Consider reverse superblock feedback in body and head row selection (default: enabled)",
    )
    parser.add_argument(
        "--group-weight", action="store_true",
        help="Use original group energies to select Q4_K/Q5_K shared scales",
    )
    parser.add_argument(
        "--search-min", action="store_true",
        help="Try adjacent 6-bit minimum codes for each Q4_K/Q5_K group",
    )
    parser.add_argument(
        "--search-q6", action="store_true",
        help="Compare four shared scale grids for Q6_K body and head; leave embedding unchanged",
    )
    parser.add_argument(
        "--feedback-span", choices=("1024", "2048", "4096", "8192", "full"), default="full",
        help="Maximum power-of-two span dividing input width, or full for the entire row (default)",
    )
    parser.add_argument(
        "--refit-scales", action="store_true",
        help="Refit shared body scales after code refinement (Q4_K/Q5_K only)",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--damp",
        type=float,
        default=0.10,
        help="Diagonal damping relative to mean power (default: 0.10)",
    )
    args = parser.parse_args(argv)
    # Apply defaults only for row selection. Explicit incompatible flags still fail below.
    args.reverse_feedback = getattr(args, "reverse_feedback", args.body_dual)
    args.energy_order = getattr(args, "energy_order", "high" if args.body_dual else None)
    args.activation_correction = getattr(args, "activation_correction", 0.125 if args.body_dual else None)
    args.projection_scale = getattr(
        args, "projection_scale", args.body_dual and not args.auto_scale and args.intra_layer == "off"
    )
    if args.feedback_span != "full":
        args.feedback_span = int(args.feedback_span)
    if args.search_min and args.bits not in (4, 5):
        parser.error("--search-min requires --bits 4 or 5")
    if args.group_weight and args.bits not in (4, 5):
        parser.error("--group-weight requires --bits 4 or 5")
    if (args.reverse_feedback or args.energy_order or args.block_mix) and not args.body_dual:
        parser.error("Additional orders and block mixing require --body-dual")
    if args.activation_correction is not None and (
        not args.body_dual or not 0 <= args.activation_correction <= 1
    ):
        parser.error("--activation-correction requires --body-dual and a value in [0,1]")
    if args.intra_layer != "off" and (args.activation_correction is None or args.ffn_scale):
        parser.error("--intra-layer requires prefix replay and cannot be combined with --ffn-scale")
    if args.projection_scale and args.intra_layer != "off":
        parser.error("--projection-scale cannot be combined with --intra-layer")
    if args.auto_scale and (args.activation_correction is None or args.intra_layer != "off"
                            or args.projection_scale or args.rkv_scale or args.ffn_scale):
        parser.error("--auto-scale requires prefix replay without fixed scaling or --intra-layer")
    if args.measure_kl and args.activation_correction is None:
        parser.error("--measure-kl requires prefix replay")
    if args.search_q6 and args.bits != 6:
        parser.error("--search-q6 requires --bits 6")
    if args.refit_scales and args.bits not in (4, 5):
        parser.error("--refit-scales requires --bits 4 or 5")
    if args.preset is None and not args.tokens and not args.calibration:
        # Preserve the original CLI for explicit short prefixes of the base text.
        if args.length is None:
            args.preset = DEFAULT_PRESET
        elif args.length > BASE[0][1]:
            matches = [name for name, docs in PRESETS.items()
                       if sum(size for _, size in docs) == args.length]
            if len(matches) != 1:
                parser.error("No unique built-in preset of this length. Select --preset by name "
                             "instead of using a token total from an earlier corpus.")
            args.preset = matches[0]
    if args.append_calibration and not args.preset:
        parser.error("--append-calibration requires a built-in preset")
    if args.preset:
        required = sum(length for _, length in PRESETS[args.preset])
        if args.length not in (None, required):
            parser.error(f"{args.preset} requires {required} positions")
        args.length = required
    if args.length is None:
        args.length = 8192
    if (
        min(args.length, args.chunk, args.tile) < 1
        or args.steps < 0
        or not 0 < args.damp <= 1
        or (args.context is not None and args.context < 1)
    ):
        parser.error("Use positive lengths, nonnegative steps and 0 < damp <= 1")
    args.output = args.output or args.checkpoint.with_suffix(f".{FORMATS[args.bits][0].name}.gguf")
    return args


def main():
    args = parse_args()
    out = args.output
    if out.exists() or out.resolve() == args.checkpoint.resolve():
        raise SystemExit(f"Refusing to overwrite {out}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    out.parent.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    torch.cuda.set_device(args.device)
    torch.cuda.reset_peak_memory_stats()
    torch.set_float32_matmul_precision("highest")
    stats = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "triton": triton.__version__,
    }
    with (
        tempfile.TemporaryDirectory(dir=out.parent, prefix=".quantize-") as tmp,
        torch.inference_mode(),
    ):
        path = Path(tmp) / "writing.gguf"
        build(args, path, stats)
        os.link(path, out)
    stats.update(
        total_s=time.perf_counter() - t,
        peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
        bytes=out.stat().st_size,
        output=str(out),
    )
    print(json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
