# CAD2BIM 团队在线评分

针对天池 CAD2BIM 的 001～005 公开样题进行团队内部评测。提交一次 ZIP，独立运行 GHT、KY、ZHJZ、GY 四套原始评分算法，保存 20 个主分及各自对照、构件分类和空间诊断。榜单按提交综合分排序。

- [产品需求](docs/requirements.md)
- [开发任务与验收](docs/development-tasks.md)
- [参考模型清单](backend/reference-manifest.json)

## 本地开发

安装 Python 3.15、uv 0.14.0、Node.js 26.15.1 和 pnpm 12.30.1。Windows 11、macOS、Linux 均使用相同锁文件。

在根目录复制 `.env.example` 为 `.env`，填写私有 `ADMIN_USERNAME`。默认本地参考目录是 `eval_references/CAD2BIM_01_GHT/datasets/AI4E-2026-sample-cad2bim`。也可在 `.env` 中用 `REFERENCE_DIR` 指定只包含五份参考 IFC 的绝对路径。参考文件的 SHA-256 见清单。

三个终端分别执行：

```sh
cd backend
uv sync --locked
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```sh
cd backend
uv run --locked python -m app.worker
```

```sh
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

浏览器访问 [http://127.0.0.1:5173](http://127.0.0.1:5173)。管理员登录后可以开通同事账号。后端首次启动按最新结构初始化 SQLite，原包和缓存留在忽略目录。

集中回归命令：

```sh
cd backend
uv run --locked python -m unittest discover -s ../tests -v
uv run --locked python ../scripts/compare_scorers.py
cd ../frontend
pnpm run build
```

第二条回归命令需要未修改的四份原项目及五个参考模型，耗时随模型体积变化。原始评分器使用各自的文件解析及几何逻辑，平台仅约束线程、增加参考缓存与标准化输出。评分版本由算法源码和科学计算依赖版本生成。

## Docker 部署

服务端使用独立项目名 `cad2bim-eval`。在服务器项目目录准备代码、私有 `.env` 和参考文件：

```text
cad2bim-eval/
├── compose.yaml
├── Dockerfile
├── backend/
├── frontend/
├── .env
├── references/
│   ├── 001/reference.ifc
│   ├── 002/reference.ifc
│   ├── 003/reference.ifc
│   ├── 004/reference.ifc
│   └── 005/reference.ifc
├── data/                 # SQLite、上传原包、任务临时目录
└── cache/                # 私有参考几何缓存
```

```sh
mkdir -p data cache
chmod 700 data cache
sudo docker compose build web
sudo docker compose up -d --no-build
sudo docker compose ps
```

在已预取锁定依赖的部署环境中，可使用 `sudo docker compose build --build-arg UV_TOOLS_IMAGE=cad2bim-eval-uv:locked-0.14.0 web` 从项目私有的依赖镜像离线安装 Python 依赖。常规联网构建使用 Dockerfile 默认的 uv 镜像。

在 `.env` 设定空闲的 `HTTP_PORT`（默认 18086），以服务器 IP 和端口直连。健康接口为 `/api/health`。Worker 默认并行度为一个提交，评分器使用 2 个线程，单个评分单元超时 1800 秒。Docker 限制 worker 3 核 CPU 和 14 GiB 内存，web 1.5 核和 1 GiB 内存。参考模型只读挂载。上传原包只能经鉴权接口下载。

### 备份、恢复、升级

在项目目录内执行，只操作本服务。备份需同时保存数据库、上传原包及私有配置；缓存可重新生成。

```sh
sudo docker compose stop worker web
sudo tar -czf cad2bim-backup-$(date +%Y%m%d-%H%M%S).tar.gz data .env
sudo docker compose start web worker
```

恢复时停本项目服务，将现有 data 改名保留，再解包备份到此目录，校验五份参考文件摘要后启动。正在进行的任务会在 worker 重启时恢复。升级前先备份，并给当前镜像打一个本项目回滚标签（例如 `sudo docker image tag cad2bim-eval:1.0.0 cad2bim-eval:rollback`），然后更新源码、构建并重建本项目容器。回滚恢复备份和对应镜像，重新运行 Compose。
