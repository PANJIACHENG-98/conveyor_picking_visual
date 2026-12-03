#!/usr/bin/env bash

PROXY_HOST="127.0.0.1"
PROXY_PORT="10808"
PROXY_URL="http://${PROXY_HOST}:${PROXY_PORT}"

# GitHub SSH 也经过上述 HTTP 代理，通过 443 端口连接。
PROXY_SSH_HOST="ssh.github.com"
PROXY_SSH_PORT="443"
PROXY_SSH_COMMAND="ssh -o Hostname=${PROXY_SSH_HOST} -p ${PROXY_SSH_PORT} -o ConnectTimeout=10 -o ProxyCommand=\"nc -X connect -x ${PROXY_HOST}:${PROXY_PORT} %h %p\""

# LFS 逐个上传模型；180 秒是网络读写等待时间，不是整个上传的时限。
PROXY_LFS_CONCURRENT_TRANSFERS="1"
PROXY_LFS_ACTIVITY_TIMEOUT="180"

# 始终配置本脚本所在工程，不受执行 source 时的当前目录影响。
PROXY_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROXY_PROJECT_DIR="$(cd -- "${PROXY_SCRIPT_DIR}/.." && pwd)"

GIT_USER_NAME="zeropanga"
GIT_USER_EMAIL="17746801531@163.com"

git_setup() {
    git config --global user.name "${GIT_USER_NAME}" || return 1
    git config --global user.email "${GIT_USER_EMAIL}" || return 1

    echo "[git] user.name=${GIT_USER_NAME}"
    echo "[git] user.email=${GIT_USER_EMAIL}"
}

proxy_on() {
    if ! command -v nc >/dev/null 2>&1; then
        echo "[ERROR] SSH 代理需要 nc，请先安装：sudo apt install netcat-openbsd"
        return 1
    fi

    # =========================
    # Shell 环境代理
    # =========================
    export http_proxy="${PROXY_URL}"
    export https_proxy="${PROXY_URL}"
    export HTTP_PROXY="${PROXY_URL}"
    export HTTPS_PROXY="${PROXY_URL}"

    export ALL_PROXY="${PROXY_URL}"
    export all_proxy="${PROXY_URL}"

    export no_proxy="localhost,127.0.0.1,::1"
    export NO_PROXY="${no_proxy}"

    # =========================
    # Git 全局配置
    # =========================
    git_setup || return 1

    git config --global http.proxy "${PROXY_URL}" || return 1
    git config --global https.proxy "${PROXY_URL}" || return 1

    # SSH 和 LFS 参数仅配置在本工程，off 时删除并恢复默认行为。
    git -C "${PROXY_PROJECT_DIR}" config --local core.sshCommand "${PROXY_SSH_COMMAND}" || return 1
    git -C "${PROXY_PROJECT_DIR}" config --local lfs.concurrenttransfers "${PROXY_LFS_CONCURRENT_TRANSFERS}" || return 1
    git -C "${PROXY_PROJECT_DIR}" config --local lfs.activitytimeout "${PROXY_LFS_ACTIVITY_TIMEOUT}" || return 1

    echo "[proxy] ON"
    echo "[proxy] ${PROXY_URL}"
    echo "[git] proxy ON"
    echo "[git] SSH=${PROXY_SSH_HOST}:${PROXY_SSH_PORT} via ${PROXY_HOST}:${PROXY_PORT}"
    echo "[lfs] concurrenttransfers=${PROXY_LFS_CONCURRENT_TRANSFERS}, activitytimeout=${PROXY_LFS_ACTIVITY_TIMEOUT}s"
}

proxy_off() {
    # =========================
    # Shell 环境代理
    # =========================
    unset http_proxy
    unset https_proxy
    unset HTTP_PROXY
    unset HTTPS_PROXY
    unset ALL_PROXY
    unset all_proxy
    unset no_proxy
    unset NO_PROXY

    # =========================
    # Git 只关闭代理
    # 不删除用户名和邮箱
    # =========================
    git config --global --unset-all http.proxy 2>/dev/null || true
    git config --global --unset-all https.proxy 2>/dev/null || true
    git -C "${PROXY_PROJECT_DIR}" config --local --unset-all core.sshCommand 2>/dev/null || true
    git -C "${PROXY_PROJECT_DIR}" config --local --unset-all lfs.concurrenttransfers 2>/dev/null || true
    git -C "${PROXY_PROJECT_DIR}" config --local --unset-all lfs.activitytimeout 2>/dev/null || true

    echo "[proxy] OFF"
    echo "[git] HTTP/HTTPS 和本工程 SSH 代理已关闭，LFS 参数已恢复默认"
}

proxy_status() {
    echo "========== Shell Proxy =========="
    echo "http_proxy=${http_proxy:-<unset>}"
    echo "https_proxy=${https_proxy:-<unset>}"
    echo "ALL_PROXY=${ALL_PROXY:-<unset>}"

    echo
    echo "========== Git User =========="
    echo "user.name=$(git config --global --get user.name 2>/dev/null || echo '<unset>')"
    echo "user.email=$(git config --global --get user.email 2>/dev/null || echo '<unset>')"

    echo
    echo "========== Git Proxy =========="
    echo "http.proxy=$(git config --global --get http.proxy 2>/dev/null || echo '<unset>')"
    echo "https.proxy=$(git config --global --get https.proxy 2>/dev/null || echo '<unset>')"

    echo
    echo "========== Project SSH / LFS =========="
    echo "project=${PROXY_PROJECT_DIR}"
    echo "core.sshCommand=$(git -C "${PROXY_PROJECT_DIR}" config --local --get core.sshCommand 2>/dev/null || echo '<unset>')"
    echo "lfs.concurrenttransfers=$(git -C "${PROXY_PROJECT_DIR}" config --local --get lfs.concurrenttransfers 2>/dev/null || echo '<default>')"
    echo "lfs.activitytimeout=$(git -C "${PROXY_PROJECT_DIR}" config --local --get lfs.activitytimeout 2>/dev/null || echo '<default>')"

    echo
    echo "========== Tunnel Test =========="
    if curl -q -s --connect-timeout 3 --max-time 10 \
        -x "${PROXY_URL}" \
        https://github.com \
        -o /dev/null; then
        echo "[proxy] GitHub HTTPS reachable via ${PROXY_URL}"
    else
        echo "[proxy] GitHub HTTPS unreachable via ${PROXY_URL}"
    fi
}

case "${1:-}" in
    on)
        proxy_on
        ;;
    off)
        proxy_off
        ;;
    status)
        proxy_status
        ;;
    git)
        git_setup
        ;;
    *)
        echo "Usage:"
        echo "  source ${PROXY_SCRIPT_DIR}/proxy.sh on"
        echo "  source ${PROXY_SCRIPT_DIR}/proxy.sh off"
        echo "  source ${PROXY_SCRIPT_DIR}/proxy.sh status"
        echo "  source ${PROXY_SCRIPT_DIR}/proxy.sh git"
        ;;
esac
