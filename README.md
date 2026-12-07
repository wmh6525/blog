# Research Lab Blog

ML/AI 연구 노트, 논문 리뷰, 코드 구현 기록을 위한 블로그.

처음 읽는 독자는 [AI 기초 설명](content/ai-basics.md) → [학습 순서](content/learn.md)에서 시작할 수 있다. [용어 사전](content/ai-glossary.md)과 [선수 논문 지도](content/paper-prerequisites.md)를 함께 제공하며, 각 글의 첫머리와 끝에 사전 개념·읽기 목표·앞뒤 글을 연결했다.

Hugo + GitHub Pages로 운영. 마크다운을 push하면 자동 배포.

---

## 셋업 가이드 (최초 1회)

### 1. GitHub 레포 생성

GitHub에서 새 레포를 만든다:
- Repository name: `blog` (또는 원하는 이름)
- Public으로 설정
- README는 추가하지 않음

### 2. 로컬에 Hugo 설치

```bash
# macOS
brew install hugo

# Linux (Ubuntu/Debian)
sudo apt install hugo

# 또는 최신 버전 직접 다운로드
# https://github.com/gohugoio/hugo/releases
```

### 3. 이 프로젝트를 로컬에 클론

```bash
# 이 폴더의 파일들을 레포에 올리기
cd blog
git init
git remote add origin https://github.com/YOUR_USERNAME/blog.git
```

### 4. PaperMod 테마 설치

```bash
git submodule add --depth=1 https://github.com/adityatelange/hugo-PaperMod.git themes/PaperMod
```

### 5. 설정 수정

`hugo.toml`에서 다음을 변경:
```toml
baseURL = "https://YOUR_USERNAME.github.io/blog/"
```

`params.socialIcons`의 GitHub URL도 변경.

### 6. 로컬 미리보기

```bash
hugo server -D
# http://localhost:1313/blog/ 에서 확인
```

### 7. GitHub에 push

```bash
git add .
git commit -m "Initial blog setup"
git branch -M main
git push -u origin main
```

### 8. GitHub Pages 활성화

1. GitHub 레포 → Settings → Pages
2. Source를 **GitHub Actions**로 선택
3. 자동으로 `.github/workflows/deploy.yml`이 실행됨
4. 몇 분 후 `https://YOUR_USERNAME.github.io/blog/` 에서 확인

---

## 새 글 작성법

### 논문 분류

논문 리뷰·서베이·관련 개념 해설과 코드 분석은 front matter에 다음 항목을 추가하면 `/papers/` 논문 모음에 자동으로 표시된다. 기존 태그·카테고리와 URL은 유지한다.

```yaml
post_group: papers
paper_library: true
topics: ["경량화·배포", "모델 아키텍처"]
fields: ["비전"]
```

`topics`는 연구 주제이며 학습법, 모델 아키텍처, 추론·효율화, 검색·RAG, 메모리·지속학습, 평가·해석, 경량화·배포, 에이전트·시스템을 사용한다. `fields`는 적용 분야이며 비전, 언어모델, 멀티모달, 시계열, 정보검색, 에이전트, 범용·이론을 사용한다. 여러 분류가 맞으면 배열에 함께 적는다. 새 분류 값은 모음의 선택지와 분류별 목록에 자동으로 반영된다.

모든 게시글은 `post_group`으로 상위 메뉴를 나눈다: 논문 리뷰·서베이·관련 코드 분석은 `papers`, 개인 학습·설계 기록은 `research`, 프로젝트·대회 구현 과정은 `devlog`, 회사 공유 논문은 `company`다. `research`와 `devlog`는 각각 `/research-notes/`, `/devlogs/`에 자동 표시된다. 논문 글은 `post_group: papers`와 `paper_library: true`를 함께 적는다. 회사 공유 논문은 기존 `content/company-papers/`에 작성한다. 논문리뷰 메뉴의 하위 항목은 `/papers/?field=비전`처럼 분야 필터에 연결한다.

### 방법 1: 직접 마크다운 작성

```bash
# 새 글 파일 생성
hugo new posts/my-new-post.md
```

또는 `content/posts/` 폴더에 직접 `.md` 파일을 생성해도 된다.

### Front matter 템플릿

```yaml
---
title: "글 제목"
date: 2026-03-18
tags: ["연구노트", "SancMamba"]
categories: ["ML/AI"]
summary: "한줄 요약"
math: true        # 수식 사용 시
toc: true         # 목차 표시
draft: false      # true면 빌드에서 제외
---
```

### 방법 2: Claude에게 마크다운 받기

Claude와 대화하며 연구 내용을 정리한 뒤, 마크다운 파일을 받아 `content/posts/`에 넣고 push.

### 발행

```bash
git add content/posts/my-new-post.md
git commit -m "Add: 새 글 제목"
git push
```

push하면 GitHub Actions가 자동으로 빌드 + 배포한다.

---

## 수식 사용법

KaTeX가 설정되어 있으므로:

```markdown
인라인 수식: $E = mc^2$

블록 수식:
$$\mathcal{L} = \sum_{t} -\log P(x_{t+1} | x_{\leq t})$$
```

## 코드 블록

````markdown
```python
import torch
model = SancMamba(config)
```
````

## 이미지

```markdown
![설명](/images/my-image.png)
```

이미지 파일은 `static/images/`에 넣으면 된다.

---

## 폴더 구조

```
blog/
├── .github/workflows/deploy.yml   # 자동 배포
├── content/
│   ├── posts/                     # 블로그 글 (마크다운)
│   └── search.md                  # 검색 페이지
├── layouts/partials/
│   └── extend_head.html           # KaTeX 수식 지원
├── static/images/                 # 이미지 파일
├── themes/PaperMod/               # 테마 (git submodule)
└── hugo.toml                      # Hugo 설정
```
