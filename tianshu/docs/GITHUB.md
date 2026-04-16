# 推送到 GitHub 说明

## 推荐仓库名

GitHub 上建议仓库名为 **`tianshu`**（全小写，URL 友好）。  
展示名（Repository description）可写：`天枢 TianShu — life structure & Zi Wei research`。

创建仓库后，把本目录下 `pyproject.toml` 里 `[project.urls]` 中的 **`OWNER`** 换成你的 GitHub 用户名或组织名。

---

## 方式 A：本仓库根目录即 `f:\test`（当前结构）

当前 Git 根目录在 `f:\test`，子目录 `tianshu/` 为 Python 项目。

在 **PowerShell** 中：

```powershell
cd f:\test
git status
git add .
git commit -m "chore: 天枢 TianShu 元数据、.gitignore、GitHub 文档"
```

在 GitHub 网页新建空仓库（不要勾选自动添加 README），命名为 `tianshu`，然后：

```powershell
git remote add origin https://github.com/<你的用户名>/tianshu.git
git branch -M main
git push -u origin main
```

若使用 SSH：

```powershell
git remote add origin git@github.com:<你的用户名>/tianshu.git
git push -u origin main
```

---

## 方式 B：只用 `tianshu` 子目录作为独立仓库（可选）

若希望 GitHub 根目录就是 `pyproject.toml` 所在目录：

1. 在 `f:\test\tianshu` 内执行 `git init`；
2. 把 `f:\test\.gitignore` 复制一份到 `tianshu` 或调整路径；
3. 在该目录 `git add` / `commit` / `remote` / `push`。

此时 GitHub 仓库名仍建议 **`tianshu`**。

---

## GitHub CLI（可选）

若已安装并登录 [`gh`](https://cli.github.com/)：

```powershell
cd f:\test
gh repo create tianshu --public --source=. --remote=origin --push
```

将 `tianshu` 换成你想要的仓库名；`--private` 可改为私有。

---

## 隐私提醒

仓库根目录若含有个人命盘 `.md` 样本，推送前请确认是否适合公开；不需要公开的文件可加入上层 `.gitignore` 或移出仓库。
