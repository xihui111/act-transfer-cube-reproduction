# 私有仓库分享与接收指南

适用仓库：[xihui111/act-transfer-cube-reproduction](https://github.com/xihui111/act-transfer-cube-reproduction)。说明核对日期：2026年11月5日。本页教你手动操作，没有代你邀请任何账号。

## 1 先理解链接与权限

私有仓库需要先授权，再由接收者登录被授权的账号访问。把链接发给别人，不会自动授予权限；不用把项目改成公开。

当前仓库属于个人账号。GitHub对此类私有仓库提供的是协作者读写权限，不能给某位协作者单独选择只读。因此，添加后，对方既能查看和下载，也能向仓库推送修改。如果只想请面试官阅读，可以单独发送项目报告和ZIP副本；如果必须使用仓库级只读授权，可以另行考虑组织仓库的细分角色，不需要为本次分享立刻迁移。[个人仓库权限说明](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/permission-levels-for-a-personal-account-repository)、[组织仓库外部协作者说明](https://docs.github.com/en/organizations/managing-user-access-to-your-organizations-repositories/managing-outside-collaborators/adding-outside-collaborators-to-repositories-in-your-organization)

先向对方要GitHub用户名，例如个人主页`github.com/example-user`中的`example-user`，核对账号头像及主页，避免把显示昵称当成唯一用户名。

## 2 由你添加协作者

用拥有仓库的`xihui111`账号登录GitHub，然后依次操作：

1. 打开本仓库首页，确认左上方仍标有`Private`。
2. 点击仓库顶部的`Settings`。窗口较窄时，该入口可能收在顶部的更多菜单中。
3. 在左侧`Access`分组进入`Collaborators`。这管理当前仓库的访问者，不是GitHub账号的全局设置。
4. 点击`Add people`，搜索对方的准确GitHub用户名。
5. 在匹配结果中选中账号，核对用户名和头像。
6. 点击添加该账号到本仓库的确认按钮，发送邀请。
7. 回到协作者列表，查看该邀请是否仍待接受。邀请发出和对方已获得权限是两个状态。

GitHub也支持按邮箱邀请，但知道用户名时，直接核对用户名通常更清楚。对方接受邀请后才获得协作者访问权限。[GitHub官方邀请步骤](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository)

**这一阶段验收：**协作者列表中出现正确账号，对方完成接受后，可以用自己的账号打开仓库首页。不要用你自己的登录状态代替对方验证。

## 3 对方接受邀请与浏览项目

请对方用收到邀请的那个GitHub账号登录，打开邀请邮件中的入口，核对仓库名称后接受。若登录了另一个账号，应先切换到被邀请账号。

接受后，打开[项目首页](https://github.com/xihui111/act-transfer-cube-reproduction)。能看到文件列表和README，才算访问成功。先按以下顺序阅读即可，不需要租卡或安装训练环境：

1. 根README，了解任务、本人工作和结果范围。
2. `docs/PROJECT_HANDOFF.md`或同目录Word交接说明，了解完整流程及参数。
3. `docs/FILE_GUIDE.md`，按文件指南定位核心代码。
4. `assets/demo.mp4`和结果图，查看已有成果。

点击文件夹名称可进入目录；目录内有README时，GitHub会在文件列表下展示说明。首页文件列表旁的句子是最近一次提交信息，不是文件夹的固定简介。

## 4 方式一 直接下载ZIP

这适合面试官或只想阅读、保存材料的人，不需要先安装Git。

1. 对方登录已获授权的账号，打开仓库首页。
2. 确认当前分支为`main`。
3. 点击文件列表上方的`Code`，选择`Download ZIP`。
4. 下载完成后解压，打开解压目录中的README和`docs`。

ZIP是所选分支当时内容的快照，不包含完整Git提交历史。以后项目有更新，需要重新下载ZIP；对ZIP解压目录运行`git pull`不能把它变成Git克隆目录。[GitHub源码归档说明](https://docs.github.com/en/repositories/working-with-files/using-files/downloading-source-code-archives)

**这一阶段验收：**解压后能看到`act`、`learning`、`configs`、`evidence`、`assets`和`docs`，文档与视频可以正常打开。仅下载ZIP不会执行项目代码。

## 5 方式二 使用Git克隆

克隆适合后续持续跟进代码的人。Git是本地版本管理工具，GitHub是托管远端仓库的平台；`clone`会建立本地工作副本，并把远端地址通常记为`origin`。[GitHub克隆步骤](https://docs.github.com/en/repositories/creating-and-managing-repositories/cloning-a-repository)

先在计划使用的终端运行：

```bash
git --version
```

能显示版本号，说明该终端可找到Git。Windows终端与WSL是不同环境，在Windows装过Git、登录过网页，不代表WSL命令行也已完成认证。

私有仓库的HTTPS克隆需要命令行认证。可以使用Git Credential Manager的网页登录，或已安装的GitHub CLI。GitHub账号密码不能直接充当HTTPS Git密码；若现有终端仍提示密码，使用合适的凭据流程，不能反复输入网页登录密码。[GitHub命令行认证说明](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/about-authentication-to-github)

如果对方已经安装GitHub CLI，可以在准备克隆的同一个终端运行：

```bash
gh auth login
```

按提示选择`GitHub.com`、`HTTPS`、通过浏览器登录；询问是否让Git使用该认证时选择同意。网页登录必须使用已接受邀请的账号。密码、验证码和令牌由账号本人操作，不需要发给你。[GitHub CLI官方入门](https://docs.github.com/en/github-cli/github-cli/quickstart)

完成认证后，选择下面一种终端执行。示例目标名为`act-transfer-cube-review`，避免与原训练目录`ACT-2`混淆；目标目录应尚不存在。

Windows PowerShell示例，保存到当前用户的下载目录：

```powershell
cd "$env:USERPROFILE\Downloads"
git clone --branch main https://github.com/xihui111/act-transfer-cube-reproduction.git act-transfer-cube-review
cd act-transfer-cube-review
git status -sb
git remote -v
```

WSL Ubuntu示例，保存在Linux家目录中的独立阅读目录：

```bash
mkdir -p ~/github-review
cd ~/github-review
git clone --branch main https://github.com/xihui111/act-transfer-cube-reproduction.git act-transfer-cube-review
cd act-transfer-cube-review
git status -sb
git remote -v
```

`--branch main`选择本项目的主分支。克隆时一般会显示接收对象和检出进度，结束后返回终端提示符。`git status -sb`应显示当前在`main`，通常带有`origin/main`；`git remote -v`应指向本项目地址。若同名目标已存在，先选择一个新的目录名，不要为了克隆删除原项目。

如果尚未准备命令行认证，用ZIP即可完成资料阅读，也可以使用已安装并登录的GitHub Desktop克隆；不必为了阅读项目立即配置SSH。

## 6 获取之后的更新

下面只适用于通过Git克隆得到的目录。

```bash
git status
git pull --ff-only
```

先确认没有需要保留的本地修改，再获取远端更新。没有新提交时通常显示`Already up to date.`；存在更新时会列出文件变化。`--ff-only`让Git只进行可以直接前移的更新，遇到分叉时停下来处理，避免自动制造一次合并。[Git官方pull说明](https://git-scm.com/docs/git-pull)

如果提示本地改动将被覆盖，先保留自己的修改，再处理更新；不要直接执行`reset --hard`或删除目录。看项目的人通常不需要`git push`，后者用于把本地提交写回远端。

## 7 下载完成后的项目检查

仅阅读Word、Markdown、图表和视频，不需要ACT训练环境。想检查下载的发布文件是否完整，可在项目根目录使用Python 3.10或以上运行：

Windows中，若`python`指向Python 3.10或以上：

```powershell
python -B scripts/check_release.py
```

WSL Ubuntu中：

```bash
python3 -B scripts/check_release.py
```

预期显示`RELEASE_CHECK_PASSED`。检查文件数会随文档版本增加，以当次manifest为准。此命令只检查文件、SHA、语法和内部链接，不导入模型，也不启动仿真、训练、评估或计时。若Python未安装，先完成材料阅读即可；这不等于项目文件损坏。

GitHub项目仅包含精选代码、参数、结果证据和演示。约20.97GB的完整归档、50条主HDF5、模型权重、优化器状态及完整轨迹仍需作者另行提供；下载仓库不等于获得全部训练资产。完整历史重放应先阅读`docs/REPRODUCE.md`，处理原始路径、依赖和SHA合同，不能拿到ZIP就直接声称完整复现通过。

## 8 常见现象怎么判断

| 现象 | 先检查什么 |
| --- | --- |
| 网页显示404 | 是否登录被邀请账号、是否已接受邀请、链接拼写是否正确 |
| 邀请发出后仍打不开 | 你看到的可能是待接受邀请；让对方先完成接受再验证 |
| 网页能看但clone失败 | 网页登录与终端认证分别核对，尤其是Windows与WSL的不同环境 |
| `Repository not found` | 同时排查地址与访问权限；它不一定表示仓库已被删除 |
| HTTPS认证失败 | 检查终端使用的账号及缓存凭据；不要继续尝试网页登录密码 |
| `destination path ... already exists` | 换一个新的克隆目标目录名，保留已有项目 |
| ZIP目录不能`git pull` | ZIP不含Git历史，重新下载ZIP，或另建目录正常clone |
| 能读代码但不能运行评估 | 仓库访问、下载完整性和训练运行环境是三个不同验收阶段 |

关于克隆失败的地址、权限与凭据排查，可对照[GitHub官方排错说明](https://docs.github.com/en/repositories/creating-and-managing-repositories/troubleshooting-cloning-errors)。

移除协作者会取消其后续远端读写访问，但不能收回对方已保存到本地的克隆或文件。因此，选择接收者时应按实际需要授权。[移除后的访问边界](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/permission-levels-for-a-personal-account-repository)

## 9 可以复制给对方的消息

> 这是我的ACT双臂方块转移仿真复现项目：
> https://github.com/xihui111/act-transfer-cube-reproduction
>
> 仓库为私有。我会按你提供的GitHub用户名发送邀请，请用该账号登录并接受后再访问。首页README介绍项目流程与结果，docs中有完整交接说明和参数，assets中有演示视频。
>
> 只阅读材料可以点Code → Download ZIP；需要持续更新可以用Git克隆。仓库含精选代码和实验结果，完整数据与权重需另行联系我。请先按阅读用途查看，不直接修改主分支。

**最终验收：**你能在协作者列表确认正确账号已获访问；对方能独立打开私有首页，并成功浏览或下载；需要持续跟进时，其克隆目录能识别`main`与正确远端。添加权限、下载文件和执行实验分别验收。
