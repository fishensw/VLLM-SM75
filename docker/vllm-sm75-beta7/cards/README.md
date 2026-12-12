# 工作台四张配置卡

从“运行配置”选择模型和场景。同一张卡可修改权重、主 KV、解码方式、并发数和高级参数。点击“保存下次启动”不会停止引擎。点击“应用并重启”会先执行模型与缓存预检，确认旧服务无在途请求，等待显存释放后启动。点击“设为开机默认”单独锁定已保存的组合。运行参数以引擎进程和模型 API 为准，右侧草稿会随编辑改变。

## 配置归属

- [card-rules.mjs](card-rules.mjs) 维护四张卡、14 个旧 ID 映射、模板选择、参数推荐和约束。旧模板在源码的 [profiles](../profiles/) 下，构建后位于两个安装根目录的 `legacy-profiles/`。新卡由 [generate.mjs](generate.mjs) 生成。旧 ID 对应原选择，加载旧档参数不会自动启动。
- [card-ui.js](card-ui.js) 提供卡内切换、按分支保留用户值、缓存切换确认和预览。高级设置可改 DCP、显存利用率、批处理、草稿和缓存。LMCache 仍执行后端预检。原生 CPU KV、自定义连接器和 LMCache 互斥。LMCache 打开后关闭推测，切回时恢复原值。
- [card-store.mjs](card-store.mjs) 将内置卡迁移为四个有效配置，保留已有个人记录。原始 JSON 首次迁移时写到数据目录的 `profiles.json.pre-cards-v1`。设置库中的 `cards-v1` 记录保存旧 ID 的差异和开机选择。发现改过的旧模板时保留独立条目。未改变的旧模板不会重复出现在运行列表。默认模板与开机设置可能由 Docker 提供。
- [install.py](install.py) 在构建期为已知 beta7 控制台安装路由、校验、运行快照、切换保护、FP8 按路拟合和 [CLI 入口](patch_entry.py)。需要 FP8 按路拟合的卡片设置 `SM75_FIT_FP8_PER_SEQ=1` 并指定 `--max-model-len -1`。生产中原 FP8 权重档保持 262,144 共享池语义。
- [patch_flashinfer.py](patch_flashinfer.py) 校验 FlashInfer 0.7.6.post1 的版本和源码摘要，只对多 token 的异步规划路径复用锁页的 int32 偏移表。按请求数与步长缓存，最多 64 种形状。它不修改其他调用方共享的 CPU 原始索引，也不关闭 GPU 同步检查。
- [patch_sidebar.py](patch_sidebar.py) 让 DSH 0.2.2-rc.5 的侧栏把原生滚动控制器传给工作区插槽，保留父容器与列表的滚动交接。同时更新安装目录和插件源目录。构建时验证源文件并做 JavaScript 语法检查。
- 新卡和旧 ID 均可通过 `SM75_PROFILE` 或启动脚本的 `--profile` 使用。Ultra 镜像的 ENTRYPOINT 为 Python，显式传参形式是 `docker run … IMAGE /opt/vllm-sm75/runtime-entrypoint.py --profile qwen4-35b-a3b-multi`。已有服务按原启动方式使用。

## 验收

```bash
# 在 docker/vllm-sm75-beta7/ 下核对源模板
node cards/test-rules.mjs

# 在装有新组件的测试镜像中核对安装产物
cd /tmp/sm75-cards
node test-store.mjs /opt/sm75-workbench/console
node test_ui.mjs /opt/sm75-workbench/console /opt/vllm-sm75/legacy-profiles
```

[test_entry.py](test_entry.py) 的首个参数是原版启动器副本，可传 `--legacy` 和 `--profiles` 指定安装产物。浏览器测试使用本地匿名数据，向 [test-browser.mjs](test-browser.mjs) 传入已安装的 console 目录和 Chrome 可执行文件路径。API 与 GPU 验收脚本仅用于隔离、可销毁的测试实例。不要将生产数据目录作为测试脚本的写入目标。

### DSH 真实登录回归

使用带全部 DSH 插件、空白数据目录、无模型挂载的临时工作台，将其服务仅映射至回环地址 `127.0.0.1:19615`。把该临时实例独有的一次性测试令牌放到受限临时文件。执行 `node test-dsh.mjs <Chrome可执行文件> <临时令牌文件> [截图路径]`。脚本会点击登录，等待原生侧栏就绪，创建空白会话，检查输入框，切到四张卡再返回，最后重新加载。测试完成后清理临时实例、转发和临时令牌。不要传入生产账号或线上令牌。

仅凭 DSH 就绪接口和控制台脚本语法无法验证侧栏是否完成渲染。正式版在无修复挂载的新容器中执行登录和冷启动回归，详见[验证记录](../../../docs/validation/v0.1.7.md)。

部署时只保留正式 Ultra 标签。切换前归档源镜像和 XML，停止旧服务后再成组备份 `profiles.json`、`workbench.sqlite` 和配套 WAL/SHM 文件。回滚时停用新实例，保留其数据副本，使用同一时点的原配置和数据库，恢复原镜像及启动配方。直接恢复旧 JSON 不能还原设置库里的默认项与迁移标记。

[参数与升级](../../../docs/configuration-v0.1.7.md) · [内核实现](../../../docs/architecture-v0.1.7.md) · [四路同条件性能和容量](../../../docs/validation/v0.1.7/kv-four.csv)
