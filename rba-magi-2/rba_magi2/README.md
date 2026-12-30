# MAGI-2 单机八卡 BF16 去噪

适用于 SandAI MAGI-2 提交 `bb7cae9e853ea0e598c585470ec6cc4bbeffaffe`。模块默认没有副作用。在所有 rank 上初始化分布式和加载模型之后、首次去噪之前调用一次。在独立推理进程中运行。

```python
from rba_magi2 import install
install("neon")
```

需要每台机器 8 个本地进程、全互联单节点 SM103、BF16 权重、FlashAttention 4 CuTe、PyTorch grouped_mm、对称内存及 Triton TMA。实测主环境 PyTorch 2.11.0+cu130。各 rank 的形状和入口必须一致。不在训练、CUDA Graph 或并发请求中使用。安装会在进程中替换 MAGI-2 模型类的前向函数。切换配置请重启推理进程。

| 选项 | 行为 |
|---|---|
| `dense` | 自研对照。每步完整计算，异步 NCCL 交换专家数据，以共享分支计算覆盖部分传输。|
| `neon` | 在每卡 11,838 行时，直接把 dispatch 数据写到对应 GPU 的路由输入。回程按原顺序 FP32 加权，合并结果直接写入目标卡的 merge 投影布局。其余形状沿用 dense。|
| `varlen` | 实验模式。每卡 8,192 到 12,288 行时使用固定上限的对称区和活动行数寻址，调整专家投影参数与回程 warp 数。其余形状回退。仅对实际测过的形状提供验证。|

主对照为 720p、102 帧、16 步、seed 42、925 个 Qwen 条件向量，93,600 个视频和 176 个音频 token，补齐至 94,704 个。仅对比预热和首个完整样本的输出。逐字节一致是相对本包 dense 的检查，不能推导与上游、其它框架、任意输入或种子等价。未开启跳步、近似 KV 复用或 FP4。保持环境变量 `RBA_EV` 未设置、`RBA_RETURN_WARPS` 未设置可复现 varlen 默认配置。

`decode4.py` 是独立可选的 4 秒音视频解码试验。在所有 rank 调用 `decode = make_decoder(dev)` 后传入已复制到每卡的视频和音频 latent，形状分别为 [48,26,45,80] 和 [176,64]，rank 0 接收结果。环境变量 MAGI2_CKPT_ROOT 指向模型根目录。限当前 Turbo-VAED 配置，rank 0–3 分时间窗，rank 4 解音频。首次构建将该进程 EAR 的注意力实现设为 PyTorch SDPA，以适配本机扩展。按正常顺序销毁进程组。本项不包含 MP4 编码。

## 追加的 BF16 配置

在新的八卡进程中选择一项，默认入口仍为 `neon`。所有配置都对每一个去噪步执行完整前向，使用 BF16 权重，不启用 Cache-DiT、稀疏近似或低比特量化。

```python
from rba_magi2 import install
install("stack9")
```

| 选项 | 改动 |
|---|---|
| `pack` | 在 `varlen` 的直接专家交换上启用 FA4 的 `pack_gqa=True`。 |
| `live` | FA4 打包 GQA 和双缓冲 NVLink 专家交换，按路由计数分配实际有数据的 gate/up GEMM 块。 |
| `segment` | 在 `live` 的 gate/up 投影前按每 1,024 条路由记录独立计数，按专家做前缀求和后写入。合并时恢复原 top-8 顺序逐项 FP32 累加。 |
| `stack9` | 在 `segment` 上加入并行 4×4 Sinkhorn、mHC 混合与 RMSNorm 融合，合并 MoE 两路输出和残差。专门的 mHC 核仅用于每卡形状 [11838, 4, 6144] 的适用输入，其它长度保留原路径。 |

`live`、`segment`、`stack9` 在每卡 8,192 至 12,288 行启用直接专家交换。所有 rank 必须在同一次调用走同一分支并具有相同的补齐后行数。不要在请求间交叠执行。变更行数前必须保证所有 rank 完成前一轮的 merge 读取。保留上游 row_range 均分与末尾 gather，独立调用该层时由调用方在变更长度前同步。每进程只安装一个配置，禁止与其它会重写同一 forward 的插件叠加。

实测结果和范围见配套对照记录。逐字节核验只覆盖特定样本的预热 1 步与首轮 16 步末态，报告的去噪时间不含文本处理或解码。量化、缓存和稀疏注意力在独立实验中评估。
