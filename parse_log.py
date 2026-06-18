#!/usr/bin/env python3
"""
strip_ansi.py - 移除 ANSI 转义序列（颜色代码等）
用法: python strip_ansi.py < input_file > output_file
或: some_command | python strip_ansi.py > clean.log
"""

import re
import sys

def strip_ansi(text):
    """
    移除 ANSI 转义序列，包括：
    - 颜色代码：\033[1;33m, \033[0m, \033[0;33m 等
    - 光标移动：\033[2J, \033[H 等
    - 其他控制序列：\033]0;title\007 等
    """
    # 移除 CSI (Control Sequence Introducer) 序列：ESC [
    # 格式：ESC [ 参数 ; 参数 命令（通常以字母结尾）
    csi_pattern = re.compile(r'\033\[[0-9;]*[A-Za-z]')
    
    # 移除 OSC (Operating System Command) 序列：ESC ]
    # 格式：ESC ] 参数 BEL（通常以 \007 或 \x07 结尾）
    osc_pattern = re.compile(r'\033\][^\a]*\a')
    
    # 移除单个 ESC 加字符的序列（如 ESC c 重置终端）
    esc_pattern = re.compile(r'\033[0-9A-Za-z]')
    
    # 按顺序应用所有模式
    text = csi_pattern.sub('', text)
    text = osc_pattern.sub('', text)
    text = esc_pattern.sub('', text)
    
    return text

def main():
    """主函数：从 stdin 读取，处理，输出到 stdout"""
    try:
        # 逐行处理，保持效率
        for line in sys.stdin:
            cleaned_line = strip_ansi(line)
            sys.stdout.write(cleaned_line)
            
            # 立即刷新输出（对于实时日志很重要）
            if not line.endswith('\n'):
                sys.stdout.flush()
    except KeyboardInterrupt:
        # 优雅地处理 Ctrl+C
        sys.exit(0)

if __name__ == '__main__':
    main()