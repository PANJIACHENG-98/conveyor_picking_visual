#!/usr/bin/env bash

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PY_FILE="main_camera.py"

CONDA_SH="${CONDA_SH:-${HOME}/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-cv}"
START_TIMEOUT_SECONDS="${START_TIMEOUT_SECONDS:-30}"
READY_LOG_PATTERN="[INFO] 相机启动成功"

LOG_DIR="${APP_DIR}/log"
LOG_FILE="${LOG_DIR}/camera.log"
PID_FILE="${LOG_DIR}/camera.pid"

mkdir -p "${LOG_DIR}"


# ============================================================
# PID 是否属于当前视觉程序
# ============================================================
is_camera_process()
{
    local pid="$1"
    local cmdline_file="/proc/${pid}/cmdline"
    local process_cwd

    if [[ ! "${pid}" =~ ^[0-9]+$ ]] || [ ! -r "${cmdline_file}" ]; then
        return 1
    fi

    if tr '\0' ' ' < "${cmdline_file}" \
        | grep -Fq -- "${APP_DIR}/${PY_FILE}"; then
        return 0
    fi

    process_cwd="$(readlink -f -- "/proc/${pid}/cwd" 2>/dev/null)"

    [ "${process_cwd}" = "${APP_DIR}" ] \
        && tr '\0' ' ' < "${cmdline_file}" \
            | grep -Fq -- "${PY_FILE}"
}


# ============================================================
# 查找 PID 文件丢失后遗留的视觉程序
# ============================================================
find_camera_process()
{
    local proc_dir
    local pid

    for proc_dir in /proc/[0-9]*; do
        pid="${proc_dir##*/}"

        if [ "${pid}" != "$$" ] && is_camera_process "${pid}"; then
            echo "${pid}"
            return 0
        fi
    done

    return 1
}


# ============================================================
# 加载 Conda 环境
# ============================================================
prepare_env()
{
    cd "${APP_DIR}" || {
        echo "[ERROR] cannot cd to ${APP_DIR}"
        exit 1
    }

    if [ ! -f "${CONDA_SH}" ]; then
        echo "[ERROR] conda.sh not found:"
        echo "        ${CONDA_SH}"
        exit 1
    fi

    # shellcheck source=/dev/null
    source "${CONDA_SH}"

    conda activate "${CONDA_ENV}" || {
        echo "[ERROR] failed to activate conda env: ${CONDA_ENV}"
        exit 1
    }

    if ! command -v python3 >/dev/null 2>&1; then
        echo "[ERROR] python3 not found in conda env: ${CONDA_ENV}"
        exit 1
    fi

    export PYTHONUNBUFFERED=1
}


# ============================================================
# 判断后台程序是否正在运行
# ============================================================
is_running()
{
    if [ ! -f "${PID_FILE}" ]; then
        local discovered_pid

        discovered_pid="$(find_camera_process)" || return 1
        echo "${discovered_pid}" > "${PID_FILE}"
        echo "[WARN] recovered running ${PY_FILE}, PID=${discovered_pid}"
        return 0
    fi

    local pid
    pid="$(cat "${PID_FILE}" 2>/dev/null)"

    if [[ ! "${pid}" =~ ^[0-9]+$ ]]; then
        echo "[WARN] invalid PID file, removing: ${PID_FILE}"
        rm -f "${PID_FILE}"
        return 1
    fi

    if kill -0 "${pid}" 2>/dev/null && is_camera_process "${pid}"; then
        return 0
    fi

    echo "[WARN] stale PID file, removing: ${PID_FILE}"
    rm -f "${PID_FILE}"
    return 1
}


# ============================================================
# 清空日志
# ============================================================
clear_log()
{
    : > "${LOG_FILE}"
}


# ============================================================
# 写启动信息
# ============================================================
write_log_header()
{
    local mode="$1"

    {
        echo "=================================================="
        echo "[START] $(date '+%Y-%m-%d %H:%M:%S')"
        echo "[MODE] ${mode}"
        echo "[APP] ${APP_DIR}/${PY_FILE}"
        echo "[CONDA_ENV] ${CONDA_ENV}"
        echo "[PYTHON] $(command -v python3)"
        echo "=================================================="
    } >> "${LOG_FILE}"
}


# ============================================================
# 前台启动
#
# 重点：
# 不使用 python | tee
#
# script 会创建伪终端 PTY，
# TensorRT / C++ / 相机 SDK 会认为自己仍连接到真实终端，
# 所以输出可以实时显示，同时写入日志。
# ============================================================
start_foreground()
{
    if is_running; then
        echo "[ERROR] ${PY_FILE} is already running in background"
        echo "[INFO] PID=$(cat "${PID_FILE}")"
        exit 1
    fi

    prepare_env

    clear_log
    write_log_header "foreground"

    echo "[INFO] starting ${PY_FILE} in foreground"
    echo "[INFO] python: $(command -v python3)"
    echo "[INFO] log: ${LOG_FILE}"
    echo

    # 让另一个终端可以通过 -s 停止前台运行的 Python 进程。
    # script 启动的 shell 写入自己的 PID，随后 exec 成 Python。
    rm -f "${PID_FILE}"

    # -q : 不打印 script 自己的开始/结束提示
    # -f : 每次输出立即 flush 到日志
    # -e : 返回被执行程序的退出码
    # -c : 执行命令
    #
    # 使用 PTY，避免 TensorRT/C++ 输出因为 pipe 而缓冲
    script \
        -q \
        -f \
        -e \
        -c "echo \$\$ > '${PID_FILE}'; exec python3 -u '${APP_DIR}/${PY_FILE}'" \
        "${LOG_FILE}"

    local exit_code=$?
    rm -f "${PID_FILE}"
    return "${exit_code}"
}


# ============================================================
# 后台启动
# ============================================================
start_background()
{
    if is_running; then
        echo "[INFO] ${PY_FILE} is already running"
        echo "[INFO] PID=$(cat "${PID_FILE}")"
        return 0
    fi

    prepare_env

    clear_log
    write_log_header "background"

    echo "[INFO] starting ${PY_FILE} in background"

    nohup python3 -u "${APP_DIR}/${PY_FILE}" \
        >> "${LOG_FILE}" 2>&1 < /dev/null &

    local pid=$!

    echo "${pid}" > "${PID_FILE}"

    echo "[INFO] waiting for camera service readiness (timeout=${START_TIMEOUT_SECONDS}s)"

    local elapsed=0
    while [ "${elapsed}" -lt "${START_TIMEOUT_SECONDS}" ]; do
        if ! kill -0 "${pid}" 2>/dev/null; then
            echo "[ERROR] ${PY_FILE} exited during startup"
            rm -f "${PID_FILE}"
            echo
            echo "================ LOG ================"
            tail -n 50 "${LOG_FILE}"
            echo "====================================="
            return 1
        fi

        if grep -Fq -- "${READY_LOG_PATTERN}" "${LOG_FILE}"; then
            echo "[INFO] started successfully"
            echo "[INFO] PID=${pid}"
            echo "[INFO] log=${LOG_FILE}"
            return 0
        fi

        sleep 1
        elapsed=$((elapsed + 1))
    done

    echo "[ERROR] camera service was not ready within ${START_TIMEOUT_SECONDS}s"
    echo "[INFO] process is still running; use '$0 -s' to stop it"
    echo "[INFO] log=${LOG_FILE}"
    tail -n 50 "${LOG_FILE}"
    return 1
}


# ============================================================
# 停止后台程序
# ============================================================
stop_app()
{
    if ! is_running; then
        echo "[INFO] ${PY_FILE} is not running"
        return 0
    fi

    local pid
    pid="$(cat "${PID_FILE}")"

    echo "[INFO] stopping ${PY_FILE}"
    echo "[INFO] PID=${pid}"

    if ! is_camera_process "${pid}"; then
        echo "[ERROR] PID ${pid} does not belong to ${PY_FILE}; refusing to stop it"
        rm -f "${PID_FILE}"
        return 1
    fi

    kill "${pid}" 2>/dev/null || true

    # 等待最多 5 秒
    for _ in {1..10}; do

        if ! kill -0 "${pid}" 2>/dev/null; then
            rm -f "${PID_FILE}"
            echo "[INFO] stopped"
            return 0
        fi

        sleep 0.5
    done

    # SIGTERM 无法退出则强杀
    if kill -0 "${pid}" 2>/dev/null; then
        echo "[WARN] process did not exit, force killing PID=${pid}"
        kill -9 "${pid}" 2>/dev/null || true
        sleep 0.2
    fi

    rm -f "${PID_FILE}"

    echo "[INFO] stopped"
}


# ============================================================
# 重启
# ============================================================
restart_app()
{
    echo "[INFO] restarting ${PY_FILE}"

    stop_app

    sleep 1

    start_background
}


# ============================================================
# 参数处理
# ============================================================
case "${1:-}" in

    "")
        start_background
        ;;

    -d)
        start_foreground
        ;;

    -s)
        stop_app
        ;;

    -r)
        restart_app
        ;;

    -h|--help)
        echo "Usage:"
        echo "  $0        后台启动"
        echo "  $0 -d     前台启动"
        echo "  $0 -s     停止"
        echo "  $0 -r     重启（后台）"
        ;;

    *)
        echo "[ERROR] unknown option: $1"
        echo
        echo "Usage:"
        echo "  $0"
        echo "  $0 -d"
        echo "  $0 -s"
        echo "  $0 -r"
        exit 1
        ;;

esac
