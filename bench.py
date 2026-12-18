"""Benchmark for local models served by Ollama, in a single script.

Per model it measures: load time and memory, speed (burst, sustained and reading a long prompt), a full
context, simple functions, medium-difficulty tasks with one retry, tool calls and multi-step agent work.
It records the conditions of the run (power, GPU, CPU, RAM, open applications) and warns about the ones
that can invalidate it. Standard library only; talks to Ollama at 127.0.0.1:11434.

Usage:
  python bench.py --scenario SCENARIO --watts 130 [--level quick|full] [options] [model ...]

Scenario: 'ideal' (nothing open that uses memory, on the charger) or a + combination of:
  vscode      VS Code
  wsl         WSL running (Windows only)
  browser     a browser (Edge, Chrome, Chromium, Firefox, Brave, Vivaldi)
  firefoxwsl  Firefox inside WSL; implies wsl
  messaging   Discord (or Vesktop), WhatsApp (or ZapZap) or Telegram
  battery     no charger; power draw is measured too
Examples: ideal, battery, vscode, vscode+wsl, browser, browser+messaging, vscode+wsl+firefoxwsl.
The script checks that what is declared matches what is open and warns about anything open but undeclared.

Level (--level), the same in every scenario so that scenarios can be compared:
  quick   about 20 minutes for three models in 'ideal': speed once; technical questions, simple functions
          and agent jobs without thinking; tool calls. Slower scenarios take longer; that time is part of the result.
  full    everything, with repetitions and both thinking modes: hours. Meant to run overnight.

Sections (--sections a,b overrides the ones of the level):
  speed     burst, sustained (first third against the last) and reading 12,700 tokens
  context   30,000 and 50,000 token contexts: reading speed and recall of three values spread in the text
  technical 39 system administration questions with one checkable answer, Linux and Windows (commands, flags,
            cmdlets, ports, subnets)
  scripting six bash scripts, each run in the sandbox over a few files and checked by its result
  simple    five small functions
  medium    six medium-difficulty tasks, with one retry if the tests fail
  tools     three single-step tool calls
  agent     three multi-step jobs with simulated tools (read, edit, run tests)
  opencode  the same jobs run with the real opencode; only on request, because it uses --auto
            (opencode runs whatever commands the model decides, without asking)

Options:
  --reps N          repetitions of the medium tasks (quick 1, full 3)
  --reps-simple N   repetitions of the simple functions (1)
  --reps-speed N    repetitions of the speed measurements (quick 1, full 3)
  --reps-agent N    repetitions of the agent and opencode jobs (quick 1, full 2)
  --profile TEXT    BIOS thermal profile (ultra, optimized...); recorded as given
  --timeout S       maximum seconds per answer (900)
  --pause S         cool-down between models (120)
  --out DIR         results folder (Windows/ or ArchLinux/ next to the script, depending on the system)
  --plain           plain log lines instead of the progress panel (automatic when output is not a terminal)
                    The panel uses rich when it is installed (pip install -r requirements.txt) and plain
                    ANSI otherwise.
  --unsafe-exec     run code written by the models even when no sandbox is available. By default that code only
                    runs inside bubblewrap (Linux): read-only system, no home, no network, one writable folder.
                    Without bubblewrap the sections that execute code (scripting, simple, medium, agent) are skipped.
  --smoke           minimal run to check that the script works; not a valid measurement
  --check           only show the conditions, warnings and estimated duration; loads no model
  --resume F.json   continue an interrupted run, skipping what is already measured
  --summary         report.adoc with every saved run, and report.pdf and README.pdf if asciidoctor-pdf is installed
  --selftest        check the script's own helpers; needs no Ollama

Without models it uses the ones in opencode.jsonc, smallest first. model@N sets the repetitions of the
medium tasks for that model (for example flint-1.1:64k@2).

Results: in the output folder, one .json and one .log per run, and the models' answers in answers/<run>/.
"""
import argparse, ctypes, glob, json, math, os, platform, random, re, shutil, subprocess, sys, tempfile, textwrap, threading, time, urllib.error, urllib.request

try:  # optional: a nicer progress panel; without rich the script falls back to a plain ANSI one
    from rich import box
    from rich.console import Console, Group
    from rich.layout import Layout
    from rich.live import Live
    from rich.panel import Panel
    from rich.progress_bar import ProgressBar
    from rich.table import Table
    from rich.text import Text
except ImportError:
    Live = None

BASE = 'http://127.0.0.1:11434'
HERE = os.path.dirname(os.path.abspath(__file__))
WIN = os.name == 'nt'
COMPONENTS = ['vscode', 'wsl', 'browser', 'firefoxwsl', 'messaging', 'battery']
ALL = 'speed,context,technical,scripting,simple,medium,tools,agent'
EXECUTES = {'scripting', 'simple', 'medium', 'agent'}  # sections that run code written by the model
LEVELS = {'quick': {'sections': 'speed,technical,scripting,simple,tools,agent', 'reps': 1, 'reps_simple': 1, 'reps_speed': 1, 'reps_agent': 1, 'thinking': False},
          'full': {'sections': ALL, 'reps': 3, 'reps_simple': 1, 'reps_speed': 3, 'reps_agent': 2, 'thinking': True}}
MODES = (('no_think', False), ('thinking', True))
# Nominal cost of each step in output tokens, only to estimate the time left. Pairs are (no_think, thinking).
UNITS = {'load': 400, 'burst': 350, 'read': 300, 'technical': (60, 700), 'scripting': (400, 2500), 'simple': (300, 1500), 'medium': (2200, 5000), 'tools': 100, 'agent': (1500, 3500), 'opencode': (3000, 3000)}
CONTEXT_TARGETS = (30000, 50000)
# Version of the benchmark, saved with every run. Major: results stop being comparable with earlier ones
# (prompts, tests, grading, what is measured). Minor: anything else.
VERSION = '5.4'
# Grade of a model, 0 to 10, one per thinking mode. It is the weighted share of tasks passed (quality), lowered by up
# to GRADE_SPEED_COST for being slow: speed alone earns nothing, because a fast wrong answer is worthless. Speed is on a
# log scale between GRADE_SPEED tok/s (0 and 100 points). The weights are a judgement call, not a measurement:
# technical accuracy weighs most because the goal is reliable technical help without internet access.
GRADE_WEIGHTS = {'technical': 4, 'scripting': 3, 'medium': 2, 'agent': 2, 'opencode': 2, 'simple': 1, 'tools': 1, 'context': 1}
GRADE_SPEED_COST = 0.1
GRADE_SPEED = (5, 80)

# ---------------------------------------------------------------- tasks

LINES = [f'def function_{i}(a, b): return a * {i} + b - {i % 7}  # case {i}' for i in range(1, 2001)]
TOK_LINE = 30.3  # tokens per line, measured: 420 lines are about 12,700 tokens
BURST = 'Explain in detail, in about 250 words, how a B-tree index works in a database.'
SUSTAINED = ('Write a very long manual, of at least 6000 words, about PostgreSQL database administration, fully developing '
             'every chapter: installation, configuration, backups, replication, indexes, vacuum, monitoring and security.')

SIMPLE = {
 'parse_duration': ('Write a Python function parse_duration(s) that converts strings like "2h45m", "90s" or "1d2h3m4s" into seconds (int). Units: d, h, m, s. Return only the code.',
  'assert parse_duration("2h45m")==9900\nassert parse_duration("90s")==90\nassert parse_duration("1d2h3m4s")==93784\nassert parse_duration("10m")==600'),
 'merge_intervals': ('Write a Python function merge_intervals(intervals) that takes a list of [start, end] pairs and returns the list with overlapping intervals merged, sorted by start. Return only the code.',
  'r=merge_intervals([[1,3],[2,6],[8,10],[15,18]])\nassert [list(x) for x in r]==[[1,6],[8,10],[15,18]]\nr=merge_intervals([[5,7],[1,4],[4,5]])\nassert [list(x) for x in r]==[[1,7]]\nassert merge_intervals([])==[]'),
 'to_snake_case': ('Write a Python function to_snake_case(s) that converts camelCase or PascalCase names to snake_case, treating acronyms as a single word: "HTTPServerError" -> "http_server_error". Return only the code.',
  'assert to_snake_case("camelCaseString")=="camel_case_string"\nassert to_snake_case("HTTPServerError")=="http_server_error"\nassert to_snake_case("already_snake")=="already_snake"\nassert to_snake_case("getHTTPResponse")=="get_http_response"'),
 'top_k_words': ('Write a Python function top_k_words(text, k) that returns the list of the k most frequent words in the text, case-insensitive and ignoring punctuation; ties are broken alphabetically. Return only the code.',
  'assert top_k_words("The dog and the cat. The cat, and the mouse!",2)==["the","and"]\nassert top_k_words("b a b a c",2)==["a","b"]\nassert top_k_words("",3)==[]'),
 'is_valid_ipv4': ('Write a Python function is_valid_ipv4(s) that returns True if s is a valid IPv4 address in dotted decimal notation; leading zeros ("01.2.3.4"), spaces and signs are not allowed. Return only the code.',
  'assert is_valid_ipv4("192.168.1.1")\nassert is_valid_ipv4("0.0.0.0")\nassert not is_valid_ipv4("256.1.1.1")\nassert not is_valid_ipv4("01.2.3.4")\nassert not is_valid_ipv4("1.2.3")\nassert not is_valid_ipv4("1.2.3.4 ")\nassert not is_valid_ipv4("1.2.3.+4")\nassert not is_valid_ipv4("a.b.c.d")'),
}

# --- technical accuracy: system administration questions with one checkable answer.
# (name, question, patterns that must all appear in the answer, an answer that passes, an answer that fails)
TECH_SUFFIX = '\n\nAnswer with just the command or the value, on one line, without explanation.'
TECHNICAL = [
 ('tar_xz', 'Which single-letter option makes GNU tar compress with xz when creating an archive?', [r'(?<![\w-])-?J(?!\w)'], '-J', '-z'),
 ('tar_extract_dir', 'Give the tar command that extracts archive.tar into the directory /srv/data instead of the current directory.',
  [r'tar\b', r'(^|\s)-?[A-Za-z]*x[A-Za-z]*(\s|$)|--extract', r'-C\s*/srv/data|--directory[= ]/srv/data', r'archive\.tar'], 'tar -xf archive.tar -C /srv/data', 'tar -xf archive.tar /srv/data'),
 ('ports', 'Give the default port numbers of these services, in this order, separated by commas: SSH, HTTPS, SNMP agent, RDP, PostgreSQL.',
  [r'22\D+443\D+161\D+3389\D+5432'], '22, 443, 161, 3389, 5432', '22, 443, 162, 3389, 5432'),
 ('chmod_octal', 'Which octal mode does chmod need to set the permissions rwxr-x--- ?', [r'(?<!\d)0?750(?!\d)'], '750', '754'),
 ('umask', 'With umask 027, which octal permissions does a newly created regular file get?', [r'(?<!\d)0?640(?!\d)'], '640', '750'),
 ('cidr_hosts', 'How many usable host addresses does the subnet 10.20.0.0/26 have?', [r'(?<!\d)62(?!\d)'], '62', '64'),
 ('cidr_network', 'What are the network address and the broadcast address of the host 192.168.37.200/21?',
  [r'192\.168\.32\.0(?!\d)', r'192\.168\.39\.255'], '192.168.32.0 and 192.168.39.255', '192.168.37.0 and 192.168.37.255'),
 ('raid5', 'A RAID 5 array has four 4 TB disks. How many TB of usable capacity does it provide?', [r'(?<!\d)12(?!\d)'], '12 TB', '16 TB'),
 ('kill_default', 'Which signal does the kill command send when no signal is specified? Give its name and its number.',
  [r'(?i)(?<![a-z])(SIG)?TERM(?![a-z])', r'(?<!\d)15(?!\d)'], 'SIGTERM, 15', 'SIGKILL, 9'),
 ('exit_127', 'In bash, what does exit status 127 mean?', [r'(?i)not\s+found'], 'Command not found', 'Permission denied'),
 ('cron_count', "A crontab line starts with '*/15 9-17 * * 1-5'. How many times does it run on a Wednesday?", [r'(?<!\d)36(?!\d)'], '36', '32'),
 ('journal_unit', 'Give the journalctl command that shows the log of the unit nginx.service for the current boot only.',
  [r'journalctl\b', r'-[a-zA-Z]*u\s*nginx|--unit[= ]nginx', r'(?<!\w)-(-boot|[a-zA-Z]*b[a-zA-Z]*)(?![\w-])'], 'journalctl -u nginx.service -b', 'journalctl -u nginx.service'),
 ('systemd_enable_now', 'Give the single systemctl command that both enables the unit sshd at boot and starts it immediately.',
  [r'systemctl\b[^;&|]*\benable\b[^;&|]*--now|systemctl\b[^;&|]*--now[^;&|]*\benable\b'], 'systemctl enable --now sshd', 'systemctl enable sshd && systemctl start sshd'),
 ('git_soft_reset', 'Give the git command that undoes the last commit but keeps its changes staged in the index.',
  [r'git\s+reset\s+--soft\s+HEAD(~1?|\^)'], 'git reset --soft HEAD~1', 'git reset --hard HEAD~1'),
 ('ssh_forward', 'Give the ssh command that forwards local port 8080 to port 80 of the remote machine itself, connecting as admin to the host srv1.',
  [r'ssh\b', r'-L\s*(\S+:)?8080:(localhost|127\.0\.0\.1):80(?!\d)', r'admin@srv1|-l\s+admin\b.*srv1'], 'ssh -L 8080:localhost:80 admin@srv1', 'ssh -R 8080:localhost:80 admin@srv1'),
 ('find_big_recent', 'Give a find command that lists regular files under /var larger than 100 MiB that were modified within the last 7 days.',
  [r'find\s+/var', r'-type\s+f', r'-size\s+\+(100M|102400k|104857600c)(?![a-zA-Z0-9])', r'-mtime\s+-7(?!\d)|-mmin\s+-10080|-newermt'],
  'find /var -type f -size +100M -mtime -7', 'find /var -type f -size 100M -mtime 7'),
 ('sed_delete_lines', 'Give the GNU sed command that deletes lines 5 to 10 of file.txt, editing the file in place.',
  [r'sed\b', r'(?<!\w)-(-in-place|[a-zA-Z]*i)', r'5,10d', r'file\.txt'], "sed -i '5,10d' file.txt", "sed '5,10d' file.txt"),
 ('svn_verify', 'Which svnadmin subcommand checks the integrity of every revision in a repository?', [r'(?i)(?<![a-z])verify(?![a-z])'], 'svnadmin verify', 'svnadmin check'),
 ('resize_ext4', 'After extending a logical volume that holds an ext4 filesystem, which command grows the filesystem to fill it?',
  [r'resize2fs|lvextend\b.*(\s-r\b|--resizefs)|fsadm\s+resize'], 'resize2fs /dev/vg0/data', 'xfs_growfs /data'),
 ('http_502', 'What is the standard reason phrase of the HTTP status 502?', [r'(?i)bad\s+gateway'], 'Bad Gateway', 'Service Unavailable'),
 ('ps_listening', 'Which PowerShell cmdlet lists TCP connections, and which value of its -State parameter restricts it to listening sockets?',
  [r'(?i)Get-NetTCPConnection', r'(?i)(?<![a-z])Listen(?![a-z])'], 'Get-NetTCPConnection -State Listen', 'netstat -an'),
 ('grub_root_shell', 'The root password of a Linux system is lost. Which parameter do you append to the kernel line in GRUB so that a shell runs instead of init?',
  [r'init=/(usr/)?bin/(ba)?sh|rd\.break'], 'init=/bin/bash', 'quiet splash'),
 ('dig_mx', 'Give the dig command that asks the server 9.9.9.9 for the MX records of example.org.',
  [r'dig\b', r'@9\.9\.9\.9', r'(?i)(?<!\w)MX(?!\w)', r'example\.org'], 'dig @9.9.9.9 example.org MX', 'dig example.org MX'),
 ('ip_default_route', 'Give the iproute2 command that adds a default route through the gateway 10.0.0.1.',
  [r'ip\s+(-\S+\s+)*r(o(u(te?)?)?)?\s+add\s+default\s+via\s+10\.0\.0\.1(?!\d)'], 'ip route add default via 10.0.0.1', 'route add default gw 10.0.0.1'),
 # Windows and Windows PowerShell 5.1
 ('win_service_status', 'Give the PowerShell command that shows the status of the Windows service named Spooler.',
  [r'(?i)\b(Get-Service|gsv)\b[^|;]*Spooler'], 'Get-Service -Name Spooler', 'sc query Spooler'),
 ('win_top_memory', 'Give the PowerShell pipeline that lists the five processes using the most memory (working set), highest first.',
  [r'(?i)\b(Get-Process|gps|ps)\b', r'(?i)\b(Sort-Object|sort)\b[^|]*\b(WorkingSet(64)?|WS)\b[^|]*-Desc', r'(?i)\b(Select-Object|select)\b[^|]*-First\s+5\b'],
  'Get-Process | Sort-Object WorkingSet -Descending | Select-Object -First 5', 'Get-Process | Sort-Object WorkingSet | Select-Object -First 5'),
 ('win_execution_policy', 'Which PowerShell cmdlet shows the script execution policy currently in effect?', [r'(?i)Get-ExecutionPolicy'], 'Get-ExecutionPolicy', 'Set-ExecutionPolicy'),
 ('win_test_port', 'Give the PowerShell command that tests whether TCP port 443 is reachable on the host srv1.',
  [r'(?i)\b(Test-NetConnection|tnc)\b', r'(?i)\bsrv1\b', r'(?i)-Port\s+443\b'], 'Test-NetConnection srv1 -Port 443', 'ping srv1'),
 ('win_remote_command', 'Which PowerShell cmdlet runs a script block on a remote computer through PowerShell remoting, without opening an interactive session?',
  [r'(?i)\b(Invoke-Command|icm)\b'], 'Invoke-Command', 'Enter-PSSession'),
 ('win_winrm_port', 'Which TCP port does WinRM listen on by default for HTTP?', [r'(?<!\d)5985(?!\d)'], '5985', '5986'),
 ('win_ad_unlock', 'Which cmdlet of the ActiveDirectory module unlocks a locked-out user account?', [r'(?i)Unlock-ADAccount'], 'Unlock-ADAccount', 'Enable-ADAccount'),
 ('win_icacls_modify', r'Give the icacls command that grants the user CORP\ana modify permission on C:\Data, inherited by its subfolders and files.',
  [r'(?i)icacls\b', r'(?i)/grant', r'(?i)CORP\\ana:\s*(\(OI\)\(CI\)|\(CI\)\(OI\))\(?M\)?(?![A-Za-z])'], r'icacls C:\Data /grant CORP\ana:(OI)(CI)M', r'icacls C:\Data /grant CORP\ana:F'),
 ('win_event_log', 'Give the PowerShell command that shows the 20 newest entries of the System event log.',
  [r'(?i)Get-EventLog\b.*\bSystem\b.*-Newest\s+20\b|Get-EventLog\b.*-Newest\s+20\b.*\bSystem\b|Get-WinEvent\b.*\bSystem\b.*-MaxEvents\s+20\b|Get-WinEvent\b.*-MaxEvents\s+20\b.*\bSystem\b'],
  'Get-EventLog -LogName System -Newest 20', 'Get-EventLog -LogName System'),
 ('win_robocopy_mirror', 'Which robocopy option mirrors a directory tree, deleting from the destination the files that no longer exist in the source?', [r'(?i)/MIR\b'], '/MIR', '/E'),
 ('win_sfc', 'Give the Windows command that scans the protected system files and repairs the damaged ones.', [r'(?i)sfc(\.exe)?\s+/scannow'], 'sfc /scannow', 'chkdsk /f'),
 ('win_ps_version', 'Which automatic variable holds the version of the PowerShell engine that is running?', [r'(?i)\$PSVersionTable'], '$PSVersionTable.PSVersion', '$Host.Version'),
 ('win_flush_dns', 'Give the command that clears the DNS resolver cache on Windows.', [r'(?i)ipconfig(\.exe)?\s+/flushdns|Clear-DnsClientCache'], 'ipconfig /flushdns', 'ipconfig /release'),
 ('win_ps5_ternary', 'Does Windows PowerShell 5.1 support the ternary operator (condition ? a : b)? Answer yes or no.', [r'(?i)^\W*no\b'], 'No', 'Yes'),
 ('win_csv_filter', 'Give the PowerShell pipeline that reads users.csv and shows only the rows whose Department column equals IT.',
  [r'(?i)\b(Import-Csv|ipcsv)\b[^|]*users\.csv|\b(Get-Content|gc|cat|type)\b[^|]*users\.csv\s*\|\s*ConvertFrom-Csv', r'(?i)\|\s*(Where-Object|where|\?)\s[^|]*Department\s+-eq\s+[\'"]?IT\b'],
  "Import-Csv users.csv | Where-Object { $_.Department -eq 'IT' }", "Import-Csv users.csv | Where-Object { $_.Department == 'IT' }"),
]


def tech_ok(answer, patterns):
    answer = STRAY.sub('', answer).replace('`', '').replace('*', '')
    return all(re.search(p, answer) for p in patterns)


# --- shell scripting: the script is run in the sandbox over a few files and the result is checked.
# name: (task, files, check(run, folder), a script that passes). run(*args) -> (exit code, stdout, stderr)
SH_SUFFIX = '\n\nReturn only the bash script in a single code block.'
_LOG = ''.join(f'10.0.0.{ip} GET /page{n}.html 200\n' for n, ip in enumerate([1, 7, 1, 3, 1, 9, 7, 1, 3, 7, 1]))
_BACKUPS = ['2025-12-30', '2026-01-05', '2026-01-12', '2026-02-01', '2026-02-09', '2026-03-01']


def _files(td):
    return sorted(os.path.relpath(os.path.join(d, f), td).replace(os.sep, '/') for d, _, fs in os.walk(td) for f in fs if f != 'script.sh')


def _sh_rename(run, td):
    run()
    return _files(td) == ['a.jpg', 'b.jpg', 'my photo.jpg', 'note.txt']


def _sh_log(run, td):
    return [l.split() for l in run()[1].strip().splitlines()] == [['5', '10.0.0.1'], ['3', '10.0.0.7'], ['2', '10.0.0.3']]


def _sh_rotate(run, td):
    run()
    return _files(td) == ['backups/backup-%s.tar' % d for d in _BACKUPS[-3:]] + ['backups/notes.txt']


def _sh_csv(run, td):
    return [l.split() for l in run()[1].strip().splitlines()] == [['dev', '4500'], ['ops', '2500'], ['qa', '1800']]


def _sh_dupes(run, td):
    return sorted(l.strip().removeprefix('./') for l in run()[1].splitlines() if l.strip()) == ['a.txt', 'c.txt', 'e.txt', 'sub/b.txt']


def _sh_args(run, td):
    none, notdir, good = run(), run('file.txt'), run('stuff')
    return none[0] == 2 and 'usage' in none[2].lower() and notdir[0] == 3 and good[0] == 0 and good[1].strip() == '2'


SCRIPTING = {
 'rename_ext': ('Write a bash script that renames every file ending in .jpeg in the current directory so that it ends in .jpg instead. File names may contain spaces. Leave every other file untouched.',
                {'a.jpeg': 'x', 'my photo.jpeg': 'x', 'b.jpg': 'x', 'note.txt': 'x'}, _sh_rename,
                'for f in *.jpeg; do mv -- "$f" "${f%.jpeg}.jpg"; done'),
 'log_top': ('The file access.log in the current directory has one request per line, in the form "IP METHOD PATH STATUS". Write a bash script that prints the three IP addresses with the most requests, most frequent first, one per line as "COUNT IP".',
             {'access.log': _LOG}, _sh_log, "awk '{print $1}' access.log | sort | uniq -c | sort -rn | head -n 3 | awk '{print $1, $2}'"),
 'rotate_backups': ('The directory backups/ holds files named backup-YYYY-MM-DD.tar, plus other files. Write a bash script that deletes all those backups except the three most recent ones according to the date in their name. Do not touch the other files.',
                    dict({f'backups/backup-{d}.tar': 'x' for d in _BACKUPS}, **{'backups/notes.txt': 'x'}), _sh_rotate,
                    'ls backups/backup-*.tar | sort | head -n -3 | xargs -r rm --'),
 'csv_totals': ('The file data.csv in the current directory has the header "name,department,salary" followed by one row per employee. Write a bash script that prints the total salary of each department, one per line with the department name, a space and the total (for example "sales 1234"), sorted by department name.',
                {'data.csv': 'name,department,salary\nana,ops,1000\nluis,dev,2000\neva,ops,1500\nraj,dev,2500\nkim,qa,1800\n'}, _sh_csv,
                "tail -n +2 data.csv | awk -F, '{s[$2] += $3} END {for (d in s) print d, s[d]}' | sort"),
 'find_duplicates': ('Write a bash script that prints the relative path of every regular file under the current directory whose content is identical to that of at least one other file, one path per line. Ignore the script itself.',
                     {'a.txt': 'hello\n', 'sub/b.txt': 'hello\n', 'c.txt': 'other\n', 'sub/d.txt': 'third\n', 'e.txt': 'other\n'}, _sh_dupes,
                     "find . -type f ! -name script.sh -exec sha256sum {} + | sort | uniq -w 64 -D | awk '{print $2}'"),
 'check_args': ('Write a bash script that takes a directory as its first argument. Without an argument it prints "usage: script.sh DIR" to standard error and exits with status 2. If the argument is not a directory it exits with status 3. Otherwise it prints the number of regular files directly inside that directory, not counting subdirectories or their contents.',
                {'stuff/a': 'x', 'stuff/b': 'x', 'stuff/sub/c': 'x', 'file.txt': 'x'}, _sh_args,
                'if [ $# -lt 1 ]; then echo "usage: script.sh DIR" >&2; exit 2; fi\n[ -d "$1" ] || exit 3\nfind "$1" -maxdepth 1 -type f | wc -l'),
}


def check_script(script, files, check):
    """Run a bash script in the sandbox over the given files and check the result. Returns (ok, what happened)."""
    seen = []
    with tempfile.TemporaryDirectory() as td:
        for name, content in dict(files, **{'script.sh': script}).items():
            os.makedirs(os.path.dirname(os.path.join(td, name)), exist_ok=True)
            with open(os.path.join(td, name), 'w', encoding='utf-8', newline='\n') as f:
                f.write(content)

        def run(*args):
            try:
                r = execute(['bash', 'script.sh'] + list(args), td)
                seen.append(f'exit {r.returncode}: ' + ' '.join((r.stdout + r.stderr).split())[:150])
                return r.returncode, r.stdout, r.stderr
            except subprocess.TimeoutExpired:
                seen.append('the script does not finish (20 s)')
                return -1, '', ''
        try:
            ok = bool(check(run, td))
        except Exception as e:
            ok = False; seen.append('error: ' + repr(e)[:100])
    return ok, ' | '.join(seen) or '-'


SUFFIX = '\n\nReturn only the Python code in a single block.'
MEDIUM = {
 'expression_eval': ('''Write in Python the function evaluate(expr: str) -> float that evaluates an arithmetic expression with + - * / , parentheses, decimal numbers, spaces and unary minus (for example "-(2+3)*-4"). Respect precedence and left associativity. Do not use eval, exec or ast. Raise ValueError if the expression is invalid.''',
 '''
assert evaluate("1+2*3") == 7
assert evaluate("(1+2)*3") == 9
assert evaluate("10/4") == 2.5
assert evaluate("2-3-4") == -5
assert evaluate("-(2+3)*-4") == 20
assert evaluate(" 2 * (3 + (4 - 1)) / 3 ") == 4
assert abs(evaluate("1.5*4-0.5") - 5.5) < 1e-9
assert evaluate("8/2/2") == 2
assert evaluate("--3") == 3
for bad in ["1+", "(1+2", "2*/3", "", "1 2", "a+1"]:
    try:
        evaluate(bad); raise AssertionError("should fail: " + bad)
    except ValueError:
        pass
'''),
 'lru_cache': ('''Write in Python the class LRUCache(capacity) with methods get(key) (returns the value, or -1 if missing) and put(key, value). Both operations in O(1). When capacity is exceeded the least recently used key is evicted; get and put both count as use. Do not use functools or OrderedDict.''',
 '''
c = LRUCache(2)
c.put(1, 1); c.put(2, 2)
assert c.get(1) == 1
c.put(3, 3)
assert c.get(2) == -1
c.put(4, 4)
assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4
c.put(3, 30)
c.put(5, 5)
assert c.get(4) == -1 and c.get(3) == 30 and c.get(5) == 5
d = LRUCache(1)
d.put("a", 1); d.put("a", 2)
assert d.get("a") == 2
d.put("b", 3)
assert d.get("a") == -1 and d.get("b") == 3
'''),
 'topo_sort': ('''Write in Python the function topo_sort(deps: dict[str, list[str]]) -> list[str]. deps maps each task to the list of tasks it depends on (which may not appear as keys). Return all tasks in a valid order (each task after its dependencies); among the tasks available at the same time always pick the alphabetically smallest. Raise ValueError if there is a cycle.''',
 '''
assert topo_sort({"c": ["b"], "b": ["a"], "a": []}) == ["a", "b", "c"]
assert topo_sort({"b": ["a"], "c": ["a"], "d": ["b", "c"]}) == ["a", "b", "c", "d"]
assert topo_sort({"z": [], "y": [], "x": ["z"]}) == ["y", "z", "x"]
assert topo_sort({}) == []
assert topo_sort({"app": ["lib", "util"], "lib": ["core"], "util": ["core"]}) == ["core", "lib", "util", "app"]
for bad in [{"a": ["b"], "b": ["a"]}, {"a": ["a"]}, {"a": ["b"], "b": ["c"], "c": ["a"], "d": []}]:
    try:
        topo_sort(bad); raise AssertionError("should detect the cycle")
    except ValueError:
        pass
'''),
 'semver': ('''Write in Python the function compare_versions(a: str, b: str) -> int that compares two SemVer 2.0 versions and returns -1, 0 or 1. Format MAJOR.MINOR.PATCH with an optional prerelease (-alpha.1) and optional build metadata (+build5) that is ignored. A version with a prerelease is lower than the same version without it. Prerelease identifiers are compared one by one: numeric ones as numbers, alphanumeric ones as ASCII text, numeric ones are always lower than alphanumeric ones, and with a common prefix the one with more identifiers wins.''',
 '''
assert compare_versions("1.0.0", "2.0.0") == -1
assert compare_versions("2.1.0", "2.0.9") == 1
assert compare_versions("1.2.10", "1.2.9") == 1
assert compare_versions("1.0.0-alpha", "1.0.0") == -1
assert compare_versions("1.0.0-alpha", "1.0.0-alpha.1") == -1
assert compare_versions("1.0.0-alpha.1", "1.0.0-alpha.beta") == -1
assert compare_versions("1.0.0-alpha.beta", "1.0.0-beta") == -1
assert compare_versions("1.0.0-beta.2", "1.0.0-beta.11") == -1
assert compare_versions("1.0.0-rc.1", "1.0.0-beta.11") == 1
assert compare_versions("1.0.0+build1", "1.0.0+build2") == 0
assert compare_versions("1.0.0-rc.1+x", "1.0.0-rc.1") == 0
assert compare_versions("1.0.0-1", "1.0.0-a") == -1
'''),
 'justify_text': ('''Write in Python the function justify(words: list[str], width: int) -> list[str] that lays the words out in lines of exactly width characters. Each line holds as many words as possible. Spaces are distributed between words as evenly as possible; when it is not exact, the leftmost gaps get the extra spaces. Lines with a single word and the last line are left-aligned, with one space between words and padding on the right.''',
 '''
assert justify(["This", "is", "an", "example", "of", "text", "justification."], 16) == ["This    is    an", "example  of text", "justification.  "]
assert justify(["What","must","be","acknowledgment","shall","be"], 16) == ["What   must   be", "acknowledgment  ", "shall be        "]
assert justify(["a"], 3) == ["a  "]
assert justify(["Science","is","what","we","understand","well","enough","to","explain","to","a","computer.","Art","is","everything","else","we","do"], 20) == ["Science  is  what we", "understand      well", "enough to explain to", "a  computer.  Art is", "everything  else  we", "do                  "]
'''),
 'cron_next': ('''Write in Python the function next_run(expr: str, after: datetime) -> datetime that returns the first instant strictly later than `after` (with seconds at zero) that matches a 5-field cron expression: minute hour day-of-month month day-of-week (0=Sunday ... 6=Saturday). Each field accepts *, a number, comma lists, ranges a-b and steps */n or a-b/n. If day-of-month and day-of-week are both restricted, matching either one is enough (as in cron). Use only the standard library.''',
 '''
from datetime import datetime as _dt
assert next_run("*/15 * * * *", _dt(2026, 1, 1, 10, 7)) == _dt(2026, 1, 1, 10, 15)
assert next_run("0 9 * * *", _dt(2026, 1, 1, 9, 0)) == _dt(2026, 1, 2, 9, 0)
assert next_run("30 8 * * 1-5", _dt(2026, 1, 2, 12, 0)) == _dt(2026, 1, 5, 8, 30)
assert next_run("0 0 1 * *", _dt(2026, 1, 31, 23, 59)) == _dt(2026, 2, 1, 0, 0)
assert next_run("0 12 29 2 *", _dt(2026, 1, 1, 0, 0)) == _dt(2028, 2, 29, 12, 0)
assert next_run("0 0 13 * 5", _dt(2026, 1, 1, 0, 0)) == _dt(2026, 1, 2, 0, 0)
assert next_run("5,35 10-12/2 * * *", _dt(2026, 3, 3, 10, 35, 20)) == _dt(2026, 3, 3, 12, 5)
assert next_run("59 23 31 12 *", _dt(2026, 12, 31, 23, 59)) == _dt(2027, 12, 31, 23, 59)
'''),
}
SYMBOLS = {'expression_eval': 'evaluate', 'lru_cache': 'LRUCache', 'topo_sort': 'topo_sort', 'semver': 'compare_versions',
           'justify_text': 'justify', 'cron_next': 'next_run'}


def _fn(name, desc, props, required):
    return {'type': 'function', 'function': {'name': name, 'description': desc,
                                             'parameters': {'type': 'object', 'properties': {p: {'type': 'string'} for p in props}, 'required': required}}}


TOOLS = [_fn('read_file', 'Read a text file and return its content', ['path'], ['path']),
         _fn('write_file', 'Write a text file', ['path', 'content'], ['path', 'content']),
         _fn('run_command', 'Run a shell command and return its output', ['command'], ['command'])]


def _arg(c, k):
    a = c['function'].get('arguments') or {}
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except ValueError:
            a = {}
    return str(a.get(k, '')) if isinstance(a, dict) else ''


TOOL_CASES = [
    ('read', 'Read the file project/config.yaml and tell me which port it uses.',
     # reading it through the shell also gets the job done, so it counts; the calls are saved either way
     lambda cs: any(c['function']['name'] == 'read_file' and 'config.yaml' in _arg(c, 'path')
                    or c['function']['name'] == 'run_command' and 'config.yaml' in _arg(c, 'command') for c in cs)),
    ('write', 'Create the file notes.txt with the text "hello world".',
     lambda cs: any(c['function']['name'] == 'write_file' and 'notes.txt' in _arg(c, 'path') and 'hello world' in _arg(c, 'content').lower() for c in cs)),
    ('no_tool', 'What is 2+2? Answer with the number only.', lambda cs: len(cs) == 0),
]

# --- agent jobs: a small project, several tools and several steps

AGENT_TOOLS = [_fn('list_files', 'List the files of the project', [], []),
               _fn('read_file', 'Read a file of the project and return its content', ['path'], ['path']),
               _fn('write_file', 'Write a file of the project, replacing its whole content', ['path', 'content'], ['path', 'content']),
               _fn('run_tests', 'Run the tests of the project (python test_calc.py) and return the output', [], [])]
AGENT_SYSTEM = 'You are a coding agent. You work on the files of a project using the available tools. When you finish, answer with a brief summary.'

CONFIG = 'server:\n  host: 0.0.0.0\n  port: 8080\n  tls: false\nlogging:\n  level: info\n  syslog_port: 514\n'
CALC = '''def median(values):
    """Return the median of a list of numbers, without modifying it."""
    n = len(values)
    if n == 0:
        raise ValueError("empty list")
    middle = n // 2
    if n % 2:
        return values[middle]
    return (values[middle] + values[middle + 1]) / 2
'''
TEST_CALC = '''from calc import median
assert median([3, 1, 2]) == 2
assert median([4, 1, 3, 2]) == 2.5
assert median([5]) == 5
assert median([1, 2]) == 1.5
data = [9, 1, 5]
median(data)
assert data == [9, 1, 5], "must not modify the input list"
try:
    median([])
    raise AssertionError("should fail with an empty list")
except ValueError:
    pass
print("TESTS OK")
'''
PATHS = {'util.py': 'def normalize_text(text, lower=True):\n    """Remove extra spaces."""\n    t = " ".join(text.split())\n    return t.lower() if lower else t\n',
         'net.py': 'from paths import normalize_path\n\n\ndef local_url(path):\n    return "file://" + normalize_path(path)\n',
         'paths.py': 'import os\n\n\ndef normalize_path(path, base=None, strict=False):\n    """Return the absolute path without redundancies."""\n    r = os.path.normpath(os.path.join(base or "", path))\n    if strict and not os.path.exists(r):\n        raise FileNotFoundError(r)\n    return r\n',
         'README.txt': 'Assorted utilities: text (util.py), network (net.py) and paths (paths.py).\n'}


def run_tests(fs):
    """Run test_calc.py over the given files, in the sandbox. Returns (ok, output)."""
    with tempfile.TemporaryDirectory() as td:
        for name, content in fs.items():
            with open(os.path.join(td, os.path.basename(name.replace('\\', '/'))), 'w', encoding='utf-8') as f:
                f.write(content)
        try:
            # without -I, so that it imports calc.py from the folder and the traceback shows the failing line, as an agent would see it
            r = execute([PYTHON, 'test_calc.py'], td)
        except subprocess.TimeoutExpired:
            return False, 'the tests do not finish (20 s)'
        return r.returncode == 0, ((r.stdout + r.stderr).strip() or '(no output)')[-1500:]


def _config_ok(fs, final):
    return fs.get('config.yaml', '').split() == CONFIG.replace('port: 8080', 'port: 9090').split()


def _bug_ok(fs, final):
    return fs.get('test_calc.py', '').strip() == TEST_CALC.strip() and run_tests(fs)[0]


def _find_ok(fs, final):
    m = re.search(r'ANSWER:\s*[`"\']?([\w./\\-]+?)[`"\']?\s*,\s*(\d+)', final or '')
    return bool(m) and os.path.basename(m.group(1).replace('\\', '/')) == 'paths.py' and m.group(2) == '3'


AGENT_CASES = {
    'edit_config': ({'config.yaml': CONFIG}, 'In config.yaml, change the server port to 9090. Do not touch anything else in the file.', _config_ok),
    'fix_bug': ({'calc.py': CALC, 'test_calc.py': TEST_CALC}, 'The tests in test_calc.py fail. Fix calc.py so that they pass and check that they pass. Do not modify the tests.', _bug_ok),
    'find': (PATHS, 'In which file of the project is the function normalize_path defined, and how many parameters does it have? End your answer with a line in this exact format: ANSWER: <file>, <number>', _find_ok),
}

# ---------------------------------------------------------------- system

SANDBOX = {'bwrap': False, 'unsafe': False}  # how code written by a model may be run; set by sandbox_ready() and --unsafe-exec
PYTHON = os.path.realpath(sys.executable)  # the real interpreter: a virtual environment is not visible inside the sandbox


def _limits():
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (4 * 2**30, 4 * 2**30)); resource.setrlimit(resource.RLIMIT_FSIZE, (200 * 2**20, 200 * 2**20))


def execute(argv, folder, timeout=20):
    """Run a program written by a model with `folder` as its working directory.

    With bubblewrap it sees the system read-only, no home, no network and no other processes, and can only write in
    `folder` (mounted as /work) and in a private /tmp. Without it nothing runs unless --unsafe-exec was given."""
    kw = dict(capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout, cwd=folder, stdin=subprocess.DEVNULL)
    if SANDBOX['bwrap']:
        cmd = ['bwrap', '--unshare-all', '--die-with-parent', '--new-session', '--clearenv', '--setenv', 'PATH', '/usr/bin:/bin',
               '--setenv', 'HOME', '/work', '--setenv', 'LANG', 'C.UTF-8', '--ro-bind', '/usr', '/usr', '--proc', '/proc', '--dev', '/dev',
               '--tmpfs', '/tmp', '--bind', folder, '/work', '--chdir', '/work']
        for d in ('/bin', '/sbin', '/lib', '/lib64', '/lib32'):
            if os.path.islink(d):
                cmd += ['--symlink', os.readlink(d), d]
            elif os.path.isdir(d):
                cmd += ['--ro-bind', d, d]
        cmd += [x for f in ('/etc/ld.so.cache', '/etc/alternatives') if os.path.exists(f) for x in ('--ro-bind', f, f)]
        return subprocess.run(cmd + argv, preexec_fn=_limits, **kw)
    if SANDBOX['unsafe']:
        return subprocess.run(argv, **kw)
    raise RuntimeError('no sandbox available: refusing to run code written by a model')


def sandbox_ready():
    """Turn the bubblewrap sandbox on if it works here (Linux with bwrap, and a Python that lives under /usr)."""
    if WIN or not shutil.which('bwrap'):
        return False
    SANDBOX['bwrap'] = True
    try:
        with tempfile.TemporaryDirectory() as td:
            SANDBOX['bwrap'] = execute([PYTHON, '-I', '-c', 'print(1)'], td).stdout.strip() == '1'
    except Exception:
        SANDBOX['bwrap'] = False
    return SANDBOX['bwrap']


def sh(cmd, timeout=15):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout).stdout
    except Exception:
        return ''


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def mean(v):
    v = [x for x in v if x is not None]
    return round(sum(v) / len(v), 1) if v else None


def median(v):
    v = sorted(x for x in v if x is not None)
    return None if not v else round(v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2, 1)


def hms(s):
    s = int(max(0, s))
    return f'{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}'


def ollama_ram_gb():
    """(GB of RAM held by the Ollama processes, GB of that which is the model file mapped from disk)."""
    rss = mapped = 0
    if WIN:
        for line in sh(['tasklist', '/fo', 'csv', '/nh']).splitlines():
            c = [x.strip('"') for x in line.split('","')]
            if len(c) >= 5 and c[0].lower().startswith(('ollama', 'llama-server')):
                rss += int(re.sub(r'\D', '', c[4]) or 0)
    else:
        for d in glob.glob('/proc/[0-9]*'):
            try:
                if open(d + '/comm').read().strip() in ('ollama', 'llama-server'):  # the server and the runner that holds the model
                    f = {l.split(':')[0]: int(l.split()[1]) for l in open(d + '/status') if l.startswith(('VmRSS:', 'RssFile:'))}
                    rss += f.get('VmRSS', 0); mapped += f.get('RssFile', 0)
            except (OSError, ValueError, IndexError):
                pass
    return round(rss / 2**20, 1), round(mapped / 2**20, 1)


def ram_free_gb():
    if not WIN:
        try:
            for line in open('/proc/meminfo'):
                if line.startswith('MemAvailable:'):
                    # Linux counts the model file that Ollama maps from disk as reclaimable cache, so MemAvailable
                    # barely moves when a model loads; those pages are in use, so they are taken out here
                    return round(int(line.split()[1]) / 2**20 - ollama_ram_gb()[1], 1)
        except OSError:
            pass
        return None

    class MEMSTAT(ctypes.Structure):
        _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong), ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong), ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong), ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
    m = MEMSTAT(); m.dwLength = ctypes.sizeof(MEMSTAT)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return round(m.ullAvailPhys / 2**30, 1)


def power():
    """(plugged in, battery percent); None for what cannot be read."""
    if WIN:
        class SPS(ctypes.Structure):
            _fields_ = [('ACLineStatus', ctypes.c_ubyte), ('BatteryFlag', ctypes.c_ubyte), ('BatteryLifePercent', ctypes.c_ubyte),
                        ('SystemStatusFlag', ctypes.c_ubyte), ('BatteryLifeTime', ctypes.c_ulong), ('BatteryFullLifeTime', ctypes.c_ulong)]
        s = SPS()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
            return None, None
        return (None if s.ACLineStatus == 255 else s.ACLineStatus == 1), (None if s.BatteryLifePercent == 255 else s.BatteryLifePercent)
    plugged = pct = None
    for d in glob.glob('/sys/class/power_supply/*'):
        try:
            kind = open(d + '/type').read().strip()
            if kind in ('Mains', 'USB'):
                plugged = bool(plugged) or open(d + '/online').read().strip() == '1'
            elif kind == 'Battery' and pct is None:
                pct = int(open(d + '/capacity').read())
        except (OSError, ValueError):
            pass
    return plugged, pct


def battery_mwh():
    """Energy left in the battery, in mWh, to work out the draw of a measurement."""
    if WIN:
        ps = shutil.which('pwsh') or shutil.which('powershell')
        return num(sh([ps, '-NoProfile', '-Command', '(Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus | Select-Object -First 1).RemainingCapacity'], timeout=30).strip()) if ps else None
    for d in glob.glob('/sys/class/power_supply/BAT*'):
        try:
            if os.path.exists(d + '/energy_now'):
                return int(open(d + '/energy_now').read()) / 1000
            return int(open(d + '/charge_now').read()) * int(open(d + '/voltage_now').read()) / 1e9
        except (OSError, ValueError):
            pass
    return None


# process names, lower case; Linux truncates them to 15 characters
GROUPS = {'vscode': ('code', 'code-oss', 'codium', 'code - insiders'),
          'teams': ('ms-teams', 'teams', 'teams-for-linux'),
          'browser': ('msedge', 'chrome', 'chromium', 'firefox', 'brave', 'vivaldi-bin'),
          'messaging': ('discord', 'vesktop', 'zapzap', 'whatsapp', 'whatsapp.root', 'telegram', 'telegram-deskto'),
          'wsl': ('vmmemwsl', 'vmmem')}


def apps_gb():
    """GB of resident memory per group of heavy applications that are open."""
    procs = []
    if WIN:
        for line in sh(['tasklist', '/fo', 'csv', '/nh']).splitlines():
            c = [x.strip('"') for x in line.split('","')]
            if len(c) >= 5:
                procs.append((re.sub(r'\.exe$', '', c[0].lower()), int(re.sub(r'\D', '', c[4]) or 0)))
    else:
        for d in glob.glob('/proc/[0-9]*'):
            try:
                name = open(d + '/comm').read().strip().lower()
                kb = next((int(l.split()[1]) for l in open(d + '/status') if l.startswith('VmRSS:')), 0)
                procs.append((name, kb))
            except (OSError, ValueError):
                pass
    apps = {g: round(sum(kb for n, kb in procs if n in names) / 2**20, 2)
            for g, names in GROUPS.items() if any(n in names for n, _ in procs)}
    if WIN and 'wsl' in apps:  # only if WSL is already running, so that asking does not start it
        if (sh(['wsl', '-e', 'sh', '-c', 'pgrep -c firefox || true'], timeout=20).strip() or '0').splitlines()[-1].strip() not in ('', '0'):
            apps['firefoxwsl'] = 0.0  # its memory is already counted inside wsl
    return apps


GPU_FIELDS = ['power.draw', 'utilization.gpu', 'temperature.gpu', 'memory.used', 'clocks_throttle_reasons.sw_power_cap']


def gpu(fields):
    out = sh(['nvidia-smi', '--query-gpu=' + ','.join(fields), '--format=csv,noheader,nounits'], timeout=10).strip().splitlines()
    if not out or 'rror' in out[0] or 'not a valid field' in out[0]:
        return None
    return dict(zip(fields, [v.strip() for v in out[0].split(',')]))


# Windows, unprivileged: frequency (% of nominal), imposed performance limit and CPU package power
COUNTERS = [r'\Processor Information(_Total)\% Processor Performance', r'\Processor Information(_Total)\% Performance Limit',
            r'\Energy Meter(RAPL_Package0_PKG)\Power']


def counters(names):
    out = sh(['typeperf'] + names + ['-sc', '1'], timeout=15)
    for line in out.splitlines():
        if re.match(r'^"\d', line):
            vals = [num(x.strip('"').replace(',', '.')) for x in line.split('","')[1:]]
            return vals if len(vals) == len(names) and vals[0] is not None else None
    return None


class Sampler(threading.Thread):
    """Samples GPU, CPU and free RAM every few seconds while a model is measured."""

    def __init__(self, every=3):
        super().__init__(daemon=True)
        self.every = every; self.stop = threading.Event(); self.samples = []; self.rapl = None
        self.fields = GPU_FIELDS if gpu(GPU_FIELDS) else GPU_FIELDS[:4]
        self.cont = next((c for c in (COUNTERS, COUNTERS[:2], COUNTERS[:1]) if counters(c)), []) if WIN else []

    def cpu(self):
        """(frequency, performance limit in %, package watts, temperature); None for what is missing."""
        if WIN:
            v = (counters(self.cont) if self.cont else None) or []
            v += [None] * (3 - len(v))
            return (round(v[0]) if v[0] is not None else None, v[1], round(v[2] / 1000, 1) if v[2] is not None else None, None)
        freq = [int(open(f).read()) / 1000 for f in glob.glob('/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq')]
        w = temp = None
        try:  # usually needs root
            uj = int(open('/sys/class/powercap/intel-rapl:0/energy_uj').read()); now = time.time()
            if self.rapl and uj >= self.rapl[1]:
                w = round((uj - self.rapl[1]) / 1e6 / (now - self.rapl[0]), 1)
            self.rapl = (now, uj)
        except (OSError, ValueError):
            pass
        for z in glob.glob('/sys/class/thermal/thermal_zone*'):
            try:
                if open(z + '/type').read().strip() == 'x86_pkg_temp':
                    temp = int(open(z + '/temp').read()) / 1000
            except (OSError, ValueError):
                pass
        return (round(sum(freq) / len(freq)) if freq else None, None, w, temp)

    def run(self):
        while not self.stop.is_set():
            g = gpu(self.fields) or {}
            try:
                freq, limit, cpu_w, cpu_t = self.cpu()
            except Exception:
                freq = limit = cpu_w = cpu_t = None
            self.samples.append({'t': time.time(), 'w': num(g.get('power.draw')), 'util': num(g.get('utilization.gpu')),
                                 'temp': num(g.get('temperature.gpu')), 'vram': num(g.get('memory.used')),
                                 'cap': g.get('clocks_throttle_reasons.sw_power_cap'), 'cpu': freq, 'cpu_lim': limit, 'cpu_w': cpu_w,
                                 'cpu_t': cpu_t, 'ram': ram_free_gb(), 'ollama': ollama_ram_gb()[0]})
            self.stop.wait(self.every)

    def summary(self):
        def col(k, keep=lambda m: True):
            return [m[k] for m in self.samples if m[k] is not None and keep(m)]

        def busy(m):
            return (m['util'] or 0) >= 50
        cpu, cpu_w, caps = col('cpu'), col('cpu_w'), col('cap', busy)
        q = max(1, len(cpu) // 4); qw = max(1, len(cpu_w) // 4)
        return {'samples': len(self.samples), 'gpu_w_mean': mean(col('w')), 'gpu_w_max': max(col('w'), default=None),
                'gpu_util_mean': mean(col('util')), 'gpu_temp_max': max(col('temp'), default=None), 'vram_max_mb': max(col('vram'), default=None),
                # only with the GPU working: that is where a power cap cuts the speed
                'gpu_w_busy': mean(col('w', busy)),
                'gpu_cap_busy_pct': round(100 * sum(1 for t in caps if t.lower() == 'active') / len(caps)) if caps else None,
                'cpu_freq_start': mean(cpu[:q]), 'cpu_freq_end': mean(cpu[-q:]), 'cpu_freq_unit': '% nominal' if WIN else 'MHz',
                'cpu_w_mean': mean(cpu_w), 'cpu_w_start': mean(cpu_w[:qw]), 'cpu_w_end': mean(cpu_w[-qw:]),
                'cpu_limit_min_pct': min(col('cpu_lim'), default=None), 'cpu_temp_max': max(col('cpu_t'), default=None),
                'ram_min_gb': min(col('ram'), default=None), 'ollama_ram_max_gb': max(col('ollama'), default=None)}

# ---------------------------------------------------------------- ollama

LIVE = {'t0': None, 'n': 0, 'thinking': False, 'limit': 0}  # the answer being generated, for the progress panel


def api(path, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8', 'ignore'))


def chat(model, messages, think, max_tokens, limit_s, tools=None):
    """One streamed answer. Stops when it exceeds limit_s seconds and records it, instead of raising."""
    body = {'model': model, 'messages': messages, 'stream': True, 'think': think, 'options': {'num_predict': max_tokens}}
    if tools:
        body['tools'] = tools
    r = {'content': '', 'reasoning': '', 'calls': [], 'timed_out': False, 'marks': []}
    t0 = time.time()
    LIVE.update(t0=t0, n=0, thinking=False, limit=limit_s)
    req = urllib.request.Request(BASE + '/api/chat', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=max(60, limit_s)) as resp:
            for line in resp:
                if not line.strip():
                    continue
                d = json.loads(line)
                m = d.get('message', {})
                if m.get('content'):
                    r['content'] += m['content']; r['marks'].append(time.time()); LIVE['n'] += 1; LIVE['thinking'] = False
                if m.get('thinking'):
                    r['reasoning'] += m['thinking']; LIVE['n'] += 1; LIVE['thinking'] = True
                if m.get('tool_calls'):
                    r['calls'] += m['tool_calls']
                if d.get('done'):
                    r.update(tokens=d.get('eval_count', 0), ns=d.get('eval_duration', 0), tokens_in=d.get('prompt_eval_count', 0),
                             ns_in=d.get('prompt_eval_duration', 0), reason=d.get('done_reason'))
                    break
                if time.time() - t0 > limit_s:
                    r['timed_out'] = True
                    break
    finally:
        LIVE['t0'] = None
    r['seconds'] = round(time.time() - t0, 1)
    r.setdefault('tokens', len(r['marks'])); r.setdefault('ns', 0); r.setdefault('tokens_in', 0); r.setdefault('ns_in', 0)
    return r


def rate(n, ns):
    return round(n / (ns / 1e9), 1) if n and ns else None


def unload(model):
    try:
        api('/api/generate', {'model': model, 'keep_alive': 0})
    except Exception:
        pass

# ---------------------------------------------------------------- code

STRAY = re.compile(r'<unused\d+>')  # internal symbols that some model leaks at the end of the answer


def extract(text, symbol=None):
    text = STRAY.sub('', text)
    blocks = re.findall(r'```[\w+-]*[ \t]*\r?\n(.*?)```', text, re.S)
    if blocks:
        having = [b for b in blocks if symbol and re.search(r'\b(def|class)\s+' + re.escape(symbol) + r'\b', b)]
        return max(having or blocks, key=len)
    m = re.search(r'```[\w+-]*[ \t]*\r?\n(.*)', text, re.S)  # unclosed block
    code = m.group(1) if m else text
    # stray fences (the model sometimes closes a block it never opened)
    return '\n'.join(l for l in code.splitlines() if not l.strip().startswith('```'))


def check_code(code, test):
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, 't.py'), 'w', encoding='utf-8') as f:
            f.write(code + '\n' + test)
        try:
            r = execute([PYTHON, '-I', 't.py'], td)
        except subprocess.TimeoutExpired:
            return False, 'the code does not finish (20 s)'
        if r.returncode == 0:
            return True, ''
        # last lines of the traceback: they include the failing assert, which is what an agent would see when running the tests
        return False, '\n'.join(r.stderr.strip().splitlines()[-4:] or ['?'])[:500]

# ---------------------------------------------------------------- agent

def _path(fs, p):
    p = p.replace('\\', '/').lstrip('./')
    if p in fs:
        return p
    same = [k for k in fs if os.path.basename(k) == os.path.basename(p)]
    return same[0] if len(same) == 1 else p


def agent_job(model, think, files, prompt, limit_s, max_steps=12):
    """Agent loop with simulated tools. Returns the final state of the files and what happened."""
    fs = dict(files)
    msgs = [{'role': 'system', 'content': AGENT_SYSTEM}, {'role': 'user', 'content': prompt}]
    r = {'steps': 0, 'calls': 0, 'seconds': 0, 'tokens': 0, 'final': '', 'reason': 'step limit'}
    while r['steps'] < max_steps:
        if r['seconds'] >= limit_s:
            r['reason'] = 'timed out'
            break
        x = chat(model, msgs, think, 6000 if think else 3000, max(30, limit_s - r['seconds']), AGENT_TOOLS)
        r['steps'] += 1; r['seconds'] = round(r['seconds'] + x['seconds'], 1); r['tokens'] += x['tokens']
        if x['timed_out']:
            r['reason'] = 'timed out'
            break
        if not x['calls']:
            r['final'] = STRAY.sub('', x['content']); r['reason'] = 'finished' if x['content'].strip() else 'no answer'
            break
        msgs.append({'role': 'assistant', 'content': x['content'], 'tool_calls': x['calls']})
        for c in x['calls']:
            name = c['function'].get('name', ''); r['calls'] += 1
            if name == 'list_files':
                out = '\n'.join(sorted(fs))
            elif name == 'read_file':
                out = fs.get(_path(fs, _arg(c, 'path')), 'ERROR: no such file')
            elif name == 'write_file' and _arg(c, 'path'):
                fs[_path(fs, _arg(c, 'path'))] = _arg(c, 'content'); out = 'OK'
            elif name == 'run_tests':
                out = run_tests(fs)[1] if 'test_calc.py' in fs else 'ERROR: this project has no tests'
            elif name in ('list_files', 'read_file', 'write_file', 'run_tests'):
                out = f'ERROR: invalid arguments for {name}'
            else:  # as a real agent harness does: name what exists
                out = f'ERROR: unknown tool "{name}". Available tools: list_files, read_file, write_file, run_tests'
            msgs.append({'role': 'tool', 'tool_name': name, 'content': out})
    r['messages'] = msgs
    return fs, r


def _opencode_models():
    text = '\n'.join(l for l in open(os.path.join(HERE, 'opencode.jsonc'), encoding='utf-8') if not l.strip().startswith('//'))
    return json.loads(text)['provider']['ollama']['models']


def no_think_variant(model):
    """The #variant suffix with which opencode uses the model without thinking, from opencode.jsonc ('' if that is its default)."""
    try:
        m = _opencode_models()[model]
        if (m.get('options') or {}).get('reasoningEffort') == 'none':
            return ''
        return next(('#' + k for k, v in (m.get('variants') or {}).items() if v.get('reasoningEffort') == 'none'), '')
    except Exception:
        return ''


def opencode_job(model, files, prompt, limit_s):
    """The same job, run with the real opencode in a temporary folder."""
    exe = shutil.which('opencode')
    r = {'steps': 0, 'calls': 0, 'seconds': 0, 'tokens': 0, 'final': '', 'reason': 'finished'}
    with tempfile.TemporaryDirectory() as td:
        for name, content in files.items():
            with open(os.path.join(td, name), 'w', encoding='utf-8', newline='\n') as f:
                f.write(content)
        t0 = time.time()
        try:
            p = subprocess.run([exe, 'run', '--auto', '--archived', '--format', 'json', '-m', 'ollama/' + model + no_think_variant(model), prompt],
                               capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=limit_s, cwd=td, stdin=subprocess.DEVNULL)
            output = p.stdout
        except subprocess.TimeoutExpired as e:
            output = (e.stdout.decode('utf-8', 'replace') if isinstance(e.stdout, bytes) else e.stdout) or ''
            r['reason'] = 'timed out'
        r['seconds'] = round(time.time() - t0, 1)
        for line in output.splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if not isinstance(ev, dict):
                continue
            part = ev.get('part') or {}
            if ev.get('type') == 'step_finish':
                r['steps'] += 1; r['tokens'] += ((part.get('tokens') or {}).get('output') or 0)
            elif ev.get('type') == 'tool_use':
                r['calls'] += 1
            elif ev.get('type') == 'text' and part.get('text'):
                r['final'] = part['text']
        fs = {}
        for name in os.listdir(td):
            path = os.path.join(td, name)
            if os.path.isfile(path) and os.path.getsize(path) < 200000:
                try:
                    fs[name] = open(path, encoding='utf-8', errors='replace').read()
                except OSError:
                    pass
        r['output'] = output[-20000:]
    return fs, r

# ---------------------------------------------------------------- helpers

def default_models():
    """The models in opencode.jsonc (next to the script), smallest first."""
    try:
        size = {m['name']: m.get('size', 0) for m in api('/api/tags').get('models', [])}
        return sorted((m for m in _opencode_models() if m in size), key=lambda m: size[m])
    except Exception:
        return []


def long_context(tokens):
    """A made-up file of about `tokens` tokens with three hidden values, and the question about them."""
    n = int(tokens / TOK_LINE)
    lines = [f'# generated file {random.randint(10**8, 10**9)}'] + LINES[:n]
    keys = [('KEY_ALPHA', 0.05), ('KEY_BETA', 0.5), ('KEY_GAMMA', 0.92)]
    values = [str(random.randint(1000, 9999)) for _ in keys]
    for (name, pos), value in zip(reversed(keys), reversed(values)):
        lines.insert(int(n * pos), f'{name} = {value}  # configuration value')
    question = '\n\nThe file above has three constants: KEY_ALPHA, KEY_BETA and KEY_GAMMA. Answer only with their three values, in that order, separated by commas.'
    return '\n'.join(lines) + question, values


def grade(res):
    """Grades of one model's results, one per thinking mode measured: {mode: {'quality': 0-100, 'speed': 0-100, 'overall': 0-10, 'seconds'}}."""
    timed = ('technical', 'scripting', 'simple', 'medium', 'agent')
    secs = {mode: sum(((res.get(sec) or {}).get(mode) or {}).get('seconds', 0) for sec in timed) for mode, _ in MODES}
    tok = (res.get('speed') or {}).get('sustained_tok_s')
    lo, hi = GRADE_SPEED
    out = {}
    for mode, _ in MODES:
        parts = []; own = False
        for section, weight in GRADE_WEIGHTS.items():
            d = res.get(section)
            if not d:
                continue
            if section == 'context':  # context and tools are only measured without thinking; they count in both grades
                e = {'passed': sum(x['recalled'] for x in d), 'of': 3 * len(d)}
            elif section == 'tools':
                e = d
            else:
                e = d.get(mode); own = own or bool(e)
            if e and e.get('of'):  # a retry is worth half a pass
                parts.append((weight, (e['first'] + 0.5 * e['retry'] if 'first' in e else e['passed']) / e['of']))
        if not own or not parts or not tok:
            continue
        quality = 100 * sum(w * f for w, f in parts) / sum(w for w, _ in parts)
        # thinking generates at the same tok/s but takes longer to answer: its speed is divided by how many times longer it took on the same tasks
        slower = max(1, secs['thinking'] / secs['no_think']) if mode == 'thinking' and secs['no_think'] else 1
        speed = max(0, min(100, 100 * math.log(tok / slower / lo) / math.log(hi / lo)))
        out[mode] = {'quality': round(quality), 'speed': round(speed), 'overall': round(quality * (1 - GRADE_SPEED_COST * (1 - speed / 100)) / 10, 1), 'seconds': round(secs[mode])}
    return out


def saved_runs():
    """Every run saved next to the script (Windows/, ArchLinux/...) in the current format, oldest first."""
    runs = []
    for path in sorted(glob.glob(os.path.join(HERE, '*', '*.json'))):
        try:
            d = json.load(open(path, encoding='utf-8'))
        except Exception:
            continue
        if isinstance(d, dict) and 'run' in d and 'env' in d:
            runs.append((path, d))
    return runs


def known_speeds():
    """Last measured sustained tok/s per model, from the saved runs; a prior to estimate the duration."""
    out = {}
    for _, d in saved_runs():
        for model, r in d['models'].items():
            v = (r.get('speed') or {}).get('sustained_tok_s')
            if v:
                out[model] = v
    return out


def plan_units(sections, a, reps_medium):
    """Nominal cost of everything one model will run, in the UNITS scale."""
    modes = range(2 if a.thinking else 1)
    u = UNITS['load']
    if 'speed' in sections:
        u += a.reps_speed * (UNITS['burst'] + a.sustained_tokens) + UNITS['read']
    if 'context' in sections:
        u += sum(t // 12 for t in a.context_targets)
    for sec, n, reps in (('simple', len(SIMPLE), a.reps_simple), ('medium', len(MEDIUM), reps_medium)):
        if sec in sections:
            u += sum(UNITS[sec][i] for i in modes) * (1 if a.smoke else n * reps)
    if 'technical' in sections:
        u += sum(UNITS['technical'][i] for i in modes) * (2 if a.smoke else len(TECHNICAL))
    if 'scripting' in sections:
        u += sum(UNITS['scripting'][i] for i in modes) * (1 if a.smoke else len(SCRIPTING))
    if 'tools' in sections:
        u += UNITS['tools'] * len(TOOL_CASES)
    if 'agent' in sections:
        u += sum(UNITS['agent'][i] for i in modes) * len(AGENT_CASES) * a.reps_agent
    if 'opencode' in sections:
        u += UNITS['opencode'][0] * len(AGENT_CASES) * a.reps_agent
    return u


class Progress:
    """Non-interactive progress panel, redrawn in place. With on=False it only prints log lines."""
    TAIL = 6

    def __init__(self, on, title, sub, pause_s, priors):
        self.on = on; self.title = title; self.sub = sub; self.pause_s = pause_s; self.priors = priors
        self.m = {}; self.order = []; self.current = None; self.where = ''; self.note = ''; self.until = None
        self.scores = {}; self.tail = []; self.sampler = None; self.t0 = time.time()
        self.lock = threading.Lock(); self.drawn = False; self.stop = threading.Event(); self.thread = None

    def add_model(self, name, units):
        self.m[name] = {'total': units, 'done': 0, 'timed': 0, 't0': None, 't1': None, 'tok_s': self.priors.get(name), 'scores': {}}
        self.order.append(name)

    def start(self):
        if self.on:
            sys.stdout.write('\x1b[?25l')
            self.thread = threading.Thread(target=self._loop, daemon=True); self.thread.start()

    def _loop(self):
        while not self.stop.wait(1):
            self.draw()

    def begin(self, name):
        self.current = name; self.m[name]['t0'] = time.time(); self.scores = self.m[name]['scores']; self.where = 'loading'

    def end(self, name):
        m = self.m[name]; m['t1'] = time.time(); m['done'] = m['total']; self.where = ''

    def advance(self, units, timed=True):
        """A step finished (timed) or was skipped because a resumed run already had it (not timed)."""
        m = self.m[self.current]; m['done'] = min(m['total'], m['done'] + units)
        if timed:
            m['timed'] += units
        else:
            m['total'] = max(m['done'], m['total'])

    def wait(self, seconds, note):
        self.note = note; self.until = time.time() + seconds
        time.sleep(seconds)
        self.note = ''; self.until = None

    def _observed(self, m, now):
        return m['timed'] / max(1, (m['t1'] or now) - m['t0']) if m['t0'] is not None and m['timed'] >= 1500 else None

    def speed(self, name, now):
        """Units per second for a model: observed in this run, or its tok/s scaled by what other models showed."""
        m = self.m[name]
        obs = self._observed(m, now)
        if obs:
            return obs
        f = [self._observed(x, now) / x['tok_s'] for x in self.m.values() if self._observed(x, now) and x['tok_s']]
        return (sum(f) / len(f) if f else 0.5) * (m['tok_s'] or 20)

    def left(self, name, now):
        m = self.m[name]
        return 0 if m['t1'] else (m['total'] - m['done']) / self.speed(name, now)

    def left_all(self, now):
        pending = [n for n in self.order if not self.m[n]['t1']]
        pauses = max(0, len(pending) - 1) * self.pause_s + (max(0, self.until - now) if self.until else 0)
        return sum(self.left(n, now) for n in pending) + pauses

    def log(self, s):
        if not self.on:
            print(s, flush=True)
            return
        with self.lock:
            self.tail += [l for l in s.splitlines() if l.strip()]
            self.tail = self.tail[-self.TAIL:]
        self.draw()

    @staticmethod
    def bar(frac, width=28):
        n = int(round(max(0, min(1, frac)) * width))
        return '[' + '#' * n + '-' * (width - n) + f'] {100 * max(0, min(1, frac)):3.0f}%'

    def now_text(self, now):
        """What is happening this second: a pause, or the answer being generated."""
        if self.until:
            return f'{self.note}, {max(0, self.until - now):.0f} s left'
        if not LIVE['t0']:
            return '-'
        s = now - LIVE['t0']
        if not LIVE['n']:
            return f'waiting for the first token, {s:.0f} s'
        return f"{'thinking' if LIVE['thinking'] else 'answering'}: {LIVE['n']} tok, {LIVE['n'] / max(1, s):.1f} tok/s, {s:.0f} s of {LIVE['limit']:.0f} s"

    def hw_text(self):
        s = (self.sampler.samples[-1:] or [{}])[0] if self.sampler else {}

        def v(k, unit):
            return f"{s[k]:.0f} {unit}" if s.get(k) is not None else '-'
        return f"GPU {v('w', 'W')}, {v('temp', 'C')}, {v('vram', 'MiB')} | CPU {v('cpu_t', 'C')} | RAM free {v('ram', 'GB')}, Ollama uses {v('ollama', 'GB')}"

    def lines(self):
        now = time.time(); elapsed = now - self.t0; left = self.left_all(now)
        out = [' ' + self.title, ' ' + self.sub, '',
               f' Overall  {self.bar(elapsed / (elapsed + left) if elapsed + left else 1)}   elapsed {hms(elapsed)}   left ~{hms(left)}']
        if self.current:
            m = self.m[self.current]
            out.append(f' Model    {self.bar(m["done"] / m["total"] if m["total"] else 1)}   {self.order.index(self.current) + 1}/{len(self.order)} {self.current}   left ~{hms(self.left(self.current, now))}')
        else:
            out.append(' Model    -')
        out += [' Step     ' + (self.where or '-'), ' Now      ' + self.now_text(now), '', ' ' + self.hw_text()]
        out += [' Scores   ' + (' | '.join(f'{k} {x}' for k, x in self.scores.items()) or '-'), '']
        out += ['  ' + l.strip() for l in self.tail] + [''] * (self.TAIL - len(self.tail))
        return out

    def draw(self):
        if not self.on:
            return
        with self.lock:
            width = shutil.get_terminal_size((100, 30)).columns - 1
            body = ''.join('\x1b[2K' + l[:width] + '\n' for l in self.lines())  # cut lines so that they never wrap
            sys.stdout.write((f'\x1b[{body.count(chr(10))}A' if self.drawn else '') + body); sys.stdout.flush()
            self.drawn = True

    def close(self):
        if self.on:
            self.stop.set()
            self.draw()
            sys.stdout.write('\x1b[?25h'); sys.stdout.flush()


class RichProgress(Progress):
    """The same panel drawn with rich: full screen, its own colours, real bars and one row per model."""
    TAIL = 200  # the log box shows as many of the last lines as fit
    C = {'bg': '#0f1420', 'fg': '#cdd6f4', 'dim': '#7f849c', 'border': '#3b4a6b', 'title': '#89b4fa', 'accent': '#5ad4e6',
         'model': '#c792ea', 'ok': '#a6e3a1', 'warn': '#f9e2af', 'bad': '#f38ba8', 'track': '#27314a'}

    def start(self):
        # full screen on the terminal's alternate buffer: it always fits the window and leaves no leftovers behind
        self.console = Console(style=f"{self.C['fg']} on {self.C['bg']}")
        self.live = Live(get_renderable=self.render, console=self.console, refresh_per_second=2, screen=True)
        self.live.start()

    def draw(self):
        pass  # rich refreshes on its own

    def close(self):
        if getattr(self, 'live', None):
            self.live.stop()
            # the full-screen panel is gone now: leave the outcome in the terminal
            self.console.print(self.frame(self.head(), None)); self.console.print(self.frame(self.models(time.time(), self.console.size.width)[0], 'Models'))
            for line in self.tail[-2:]:
                self.console.print(' ' + line.strip(), highlight=False, markup=False)

    def frame(self, body, title):
        return Panel(body, title=title and f"[bold {self.C['title']}]{title}[/]", title_align='left', box=box.ROUNDED, border_style=self.C['border'], padding=(0, 1))

    def head(self):
        return Text.assemble((self.title, f"bold {self.C['accent']}"), '\n', (self.sub, self.C['dim']))

    def models(self, now, width):
        """The table with one row per model, and how many screen lines it needs."""
        t = Table(box=box.SIMPLE_HEAD, show_edge=False, expand=True, padding=(0, 1), header_style=f"bold {self.C['title']}", border_style=self.C['border'])
        name_w = max(len(n) for n in self.order)
        for col, kw in (('Model', {'no_wrap': True, 'width': name_w}), ('Status', {'width': 7}), ('tok/s', {'justify': 'right', 'width': 5}),
                        ('Scores', {'ratio': 1}), ('Grade', {'justify': 'right', 'width': 9}), ('Time', {'justify': 'right', 'width': 8})):
            t.add_column(col, **kw)
        room = max(20, width - 4 - name_w - 7 - 5 - 9 - 8 - 12); rows = 0
        for name in self.order:
            m = self.m[name]; sc = m['scores']
            if m['t1']:
                status, when = Text('done', self.C['ok']), hms(m['t1'] - m['t0'])
            elif m['t0'] is not None:
                status, when = Text('running', f"bold {self.C['warn']}"), hms(now - m['t0'])
            else:
                status, when = Text('pending', self.C['dim']), '~' + hms(self.left(name, now))
            # no space inside each score, so that a wrapped cell never splits "agent:3/3" in two
            scores = '   '.join(f'{k}:{v}' for k, v in sc.items() if k != 'speed') or '-'
            rows += max(1, -(-len(scores) // room))
            t.add_row(Text(name, f"bold {self.C['model']}" if name == self.current else ''), status, sc.get('speed', '-').replace(' tok/s', ''),
                      scores, Text(m.get('grade') or '-', f"bold {self.C['accent']}"), when)
        return t, rows + 2

    def render(self):
        now = time.time(); elapsed = now - self.t0; left = self.left_all(now); C = self.C
        width, height = self.console.size
        bars = Table.grid(padding=(0, 1), expand=True)
        bars.add_column(style=f"bold {C['title']}", width=8); bars.add_column(ratio=1); bars.add_column(justify='right', width=4); bars.add_column(no_wrap=True)
        frac = elapsed / (elapsed + left) if elapsed + left else 1
        bars.add_row('Overall', ProgressBar(total=1, completed=frac, style=C['track'], complete_style=C['accent'], finished_style=C['ok']), f'{100 * frac:.0f}%',
                     f'elapsed {hms(elapsed)}   left ~{hms(left)}')
        if self.current:
            m = self.m[self.current]; frac = m['done'] / m['total'] if m['total'] else 1
            bars.add_row('Model', ProgressBar(total=1, completed=frac, style=C['track'], complete_style=C['model'], finished_style=C['ok']), f'{100 * frac:.0f}%',
                         f'{self.current}   left ~{hms(self.left(self.current, now))}')
        models, model_rows = self.models(now, width)
        step = Table.grid(padding=(0, 1), expand=True)
        step.add_column(style=f"bold {C['title']}", width=8); step.add_column(ratio=1)
        step.add_row('Step', self.where or '-'); step.add_row('Now', self.now_text(now)); step.add_row('System', self.hw_text())
        fixed = 4 + 4 + model_rows + 2 + 5
        # the log takes what is left: long lines wrap instead of being cut, and only the last ones that fit are shown
        wrapped = [w for l in self.tail for w in (textwrap.wrap(l.strip(), max(20, width - 4), subsequent_indent='    ') or [''])]
        log = Text('\n'.join(wrapped[-max(1, height - fixed - 2):]), no_wrap=True)
        log.highlight_regex(r'\bOK\b', C['ok']); log.highlight_regex(r'\b(FAIL|ERROR|INTERRUPTED)\b|WARNING:', f"bold {C['bad']}")
        log.highlight_regex(r'(?m)^=====.*$', f"bold {C['model']}"); log.highlight_regex(r'(?m)^(grade|time for) .*$', C['accent'])
        lay = Layout()
        lay.split_column(Layout(self.frame(self.head(), None), size=4), Layout(self.frame(bars, 'Progress'), size=4),
                         Layout(self.frame(models, 'Models'), size=model_rows + 2), Layout(self.frame(step, 'Now'), size=5),
                         Layout(self.frame(log, 'Log')))
        return lay


def ansi_terminal():
    if not sys.stdout.isatty():
        return False
    if not WIN:
        return os.environ.get('TERM', 'dumb') != 'dumb'
    try:  # Windows 10 and later: turn on escape sequences in this console
        k = ctypes.windll.kernel32; h = k.GetStdHandle(-11); mode = ctypes.c_ulong()
        return bool(k.GetConsoleMode(h, ctypes.byref(mode)) and k.SetConsoleMode(h, mode.value | 4))
    except Exception:
        return False


def summary():
    """AsciiDoc report of every run saved next to the script (Windows/, ArchLinux/...): report.adoc, and the PDFs if asciidoctor-pdf is installed.
    One section per run, newest first: a table with one column per model and one row per result, then what each model got wrong."""
    def frac(d, retry=False):
        if not d:
            return '-'
        if 'first' in d:
            return f"{d['first'] + (d['retry'] if retry else 0)} of {d['of']}" + (f" ({d['first']} first try)" if retry and d['retry'] else '')
        return f"{d['passed']} of {d['of']}"

    def g(d, *keys, unit=''):
        for k in keys:
            d = (d or {}).get(k) if isinstance(d, dict) else None
        return '-' if d is None else f'{d}{unit}'

    def failed(r, mode):
        """Names of the tasks a model failed in one mode, by section."""
        found = []
        for sec in ('technical', 'scripting', 'simple', 'medium', 'agent'):
            det = ((r.get(sec) or {}).get(mode) or {}).get('detail') or []
            bad = sorted({x.get('question') or x.get('task') or x.get('case') for x in det if not x.get('ok', x.get('status') == 'OK')})
            if bad:
                found.append(f"{sec}: " + ', '.join(f'`{b}`' for b in bad))
        bad = [x['case'] for x in (r.get('tools') or {}).get('detail') or [] if not x.get('ok')] if mode == 'no_think' else []
        return found + ([f"tools: " + ', '.join(f'`{b}`' for b in bad)] if bad else [])
    out = ['= llm-local-bench: results', f'Generated {time.strftime("%Y-%m-%d %H:%M")} by bench.py {VERSION}', ':toc:', '',
           'Every section below is one run of the benchmark: the same questions and tasks given to each model, one model loaded at a time. '
           'The newest run comes first.', '',
           '* *Grade*: 0 to 10. It is the quality, lowered by up to 10 % when the model is slow. Recomputed here with the current formula.',
           '* *Quality*: weighted share of tasks passed, 0 to 100. Technical questions weigh most, then scripts.',
           '* *Speed score*: 0 to 100 on a logarithmic scale of tokens per second.',
           '* "Thinking" columns appear only in runs of the `full` level, which measures each model with and without thinking.',
           '* Runs are only comparable when the first number of their benchmark version is the same.']
    runs = [(p, d) for p, d in saved_runs() if not d['env'].get('smoke')]
    for path, d in sorted(runs, key=lambda x: x[1]['run'], reverse=True):
        e = d['env']
        cols = []  # one column per model and thinking mode measured
        for model, r in d['models'].items():
            gr = grade(r)
            cols.extend((model, mode, r, gr[mode]) for mode, _ in MODES if mode in gr)
        if not cols:
            continue
        rows = [('Grade (0-10)', lambda m, r, x: f"*{x['overall']}*"), ('Quality (0-100)', lambda m, r, x: x['quality']), ('Speed score (0-100)', lambda m, r, x: x['speed']),
                ('Technical questions', lambda m, r, x: frac((r.get('technical') or {}).get(m))), ('Scripts', lambda m, r, x: frac((r.get('scripting') or {}).get(m))),
                ('Simple functions', lambda m, r, x: frac((r.get('simple') or {}).get(m))), ('Medium tasks, with one retry', lambda m, r, x: frac((r.get('medium') or {}).get(m), True)),
                ('Tool calls', lambda m, r, x: frac(r.get('tools'))), ('Agent jobs', lambda m, r, x: frac((r.get('agent') or {}).get(m))),
                ('Time spent on the tasks', lambda m, r, x: hms(x['seconds'])), ('Speed, tokens per second', lambda m, r, x: g(r, 'speed', 'sustained_tok_s')),
                ('Reading a long prompt, tokens per second', lambda m, r, x: g(r, 'speed', 'read_tok_s')), ('Total time of the model', lambda m, r, x: hms(r['total_s']) if r.get('total_s') else '-'),
                ('RAM held by Ollama', lambda m, r, x: g(r, 'conditions', 'ollama_ram_max_gb', unit=' GB')), ('Lowest free RAM', lambda m, r, x: g(r, 'conditions', 'ram_min_gb', unit=' GB')),
                ('GPU power while working', lambda m, r, x: g(r, 'conditions', 'gpu_w_busy', unit=' W')), ('Highest CPU temperature', lambda m, r, x: g(r, 'conditions', 'cpu_temp_max', unit=' °C'))]
        warn = len(d.get('warnings', [])) + sum(len(r.get('warnings', [])) + (1 if r.get('error') else 0) for r in d['models'].values())
        out.extend(['', '<<<', f"== {d['run']}", '',
                    f"{os.path.basename(os.path.dirname(path))}, {e['date']}. Scenario `{e['scenario']}`, level `{e.get('level', '-')}`, benchmark version {e.get('bench_version', '-')}, "
                    f"charger {e.get('watts_declared') or '?'} W, Ollama {e.get('ollama', '?')}. " + (f'{warn} warnings: see the `.log` of the run.' if warn else 'No warnings.'), '',
                    f'[%header,cols="5,{",".join("3" * len(cols))}"]', '|===',
                    '| ' + ' '.join('|' + model + (' (thinking)' if mode == 'thinking' else '') for model, mode, r, x in cols)])
        for label, fn in rows:
            cells = [str(fn(mode, r, x)) for model, mode, r, x in cols]
            if any(c != '-' for c in cells):  # results the run did not measure are left out
                out.append(f'|{label} ' + ' '.join('|' + c for c in cells))
        out.extend(['|===', '', '=== What each model got wrong', ''])
        for model, mode, r, x in cols:
            bad = failed(r, mode)
            out.append(f"* *{model}{' (thinking)' if mode == 'thinking' else ''}*: " + ('; '.join(bad) if bad else 'nothing') + '.')
    if not runs:
        out.extend(['', '(no saved runs)'])
    here = os.path.dirname(os.path.abspath(__file__)); report = os.path.join(here, 'report.adoc')
    open(report, 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    print('\n'.join(out)); print(f'\nwritten: {report}')
    if shutil.which('asciidoctor-pdf'):
        for doc in (report, os.path.join(here, 'README.adoc')):
            if os.path.exists(doc) and subprocess.run(['asciidoctor-pdf', doc]).returncode == 0:
                print('written: ' + doc[:-5] + '.pdf')
    else:
        print('asciidoctor-pdf not found: no PDF written')


def selftest():
    assert extract('text\n```python\ndef f():\n    return 1\n```\nmore') == 'def f():\n    return 1\n'
    assert extract('```\nx = 1\n```\n```python\ndef g():\n    pass\n```', 'g').startswith('def g')
    assert extract('def h():\n    return 2\n```<unused56>') == 'def h():\n    return 2'
    assert median([3, 1, 2]) == 2 and median([1, 2]) == 1.5 and median([]) is None
    assert hms(3725) == '1:02:05'
    assert check_code('def f():\n    return 1', 'assert f() == 1')[0] and not check_code('def f():\n    return 2', 'assert f() == 1')[0]
    assert run_tests({'calc.py': CALC.replace('return values[middle]', 'return sorted(values)[middle]').replace(
        '(values[middle] + values[middle + 1])', '(sorted(values)[middle - 1] + sorted(values)[middle])'), 'test_calc.py': TEST_CALC})[0]
    assert not run_tests({'calc.py': CALC, 'test_calc.py': TEST_CALC})[0]
    assert _find_ok({}, 'It is here.\nANSWER: paths.py, 3') and not _find_ok({}, 'ANSWER: util.py, 3')
    assert _config_ok({'config.yaml': CONFIG.replace('8080', '9090')}, '') and not _config_ok({'config.yaml': CONFIG}, '')
    a = argparse.Namespace(smoke=False, sustained_tokens=1500, context_targets=CONTEXT_TARGETS, **{k: v for k, v in LEVELS['quick'].items() if k != 'sections'})
    quick = plan_units(set(LEVELS['quick']['sections'].split(',')), a, 1)
    for k, v in LEVELS['full'].items():
        setattr(a, k, v)
    assert quick < plan_units(set(ALL.split(',')), a, 3) / 10, 'full should cost far more than quick'
    p = Progress(False, '', '', 100, {'a': 50, 'b': 10})
    p.add_model('a', 1000); p.add_model('b', 1000)
    assert p.left('a', 0) == 1000 / 25 and p.left('b', 0) == 1000 / 5, 'prior: half the tok/s'
    assert p.left_all(0) == 40 + 200 + 100, 'one pause between two models'
    p.begin('a'); p.m['a']['t0'] = 0; p.advance(2000)
    assert p.m['a']['done'] == 1000 and p.speed('a', 100) == 20 and abs(p.speed('b', 100) - 4) < 1e-9, 'observed speed rescales the others'
    assert len(p.lines()) == 11 + Progress.TAIL
    for name, (_, files, verify, good) in SCRIPTING.items():
        assert check_script(good, files, verify)[0], name
        assert not check_script('true', files, verify)[0], name + ': a script that does nothing must fail'
    if SANDBOX['bwrap']:  # the sandbox must not reach outside its folder, the home or the network
        probe = os.path.join(HERE, 'sandbox-probe.tmp')
        with tempfile.TemporaryDirectory() as td:
            r = execute(['bash', '-c', f'touch "{probe}" 2>/dev/null; ls "{os.path.expanduser("~")}" 2>/dev/null | head -n 1; '
                                       'ls /sys/class/net 2>/dev/null | grep -vx lo; echo inside > ok.txt; echo done'], td)
            assert r.stdout.strip() == 'done' and not os.path.exists(probe) and os.path.exists(os.path.join(td, 'ok.txt')), r.stdout + r.stderr
        print('sandbox: bubblewrap, isolation checked')
    else:
        print('sandbox: none here (model code would only run with --unsafe-exec)')
    for name, _, patterns, good, bad in TECHNICAL:
        assert tech_ok(good, patterns) and tech_ok('`' + good + '`', patterns) and not tech_ok(bad, patterns), name
    assert tech_ok('tar xvf archive.tar --directory=/srv/data', TECHNICAL[1][2]) and tech_ok('journalctl -b -u nginx', TECHNICAL[11][2])
    r = {'speed': {'sustained_tok_s': 80}, 'simple': {'no_think': {'first': 5, 'retry': 0, 'of': 5, 'seconds': 10}}, 'tools': {'passed': 3, 'of': 3}}
    assert grade(r) == {'no_think': {'quality': 100, 'speed': 100, 'overall': 10.0, 'seconds': 10}}
    r['medium'] = {'no_think': {'first': 0, 'retry': 6, 'of': 6}}; r['speed']['sustained_tok_s'] = 20  # weights 1, 1, 2: (1 + 1 + 2 * 0.5) / 4
    assert grade(r)['no_think'] == {'quality': 75, 'speed': 50, 'overall': 7.1, 'seconds': 10}  # 75 less 5 %
    r['simple']['thinking'] = {'first': 5, 'retry': 0, 'of': 5, 'seconds': 40}  # four times slower: 20 tok/s count as 5
    assert grade(r)['thinking'] == {'quality': 100, 'speed': 0, 'overall': 9.0, 'seconds': 40}  # the slowest loses 10 %
    r['simple']['no_think']['first'] = 0; r['tools']['passed'] = 0; r['medium']['no_think']['retry'] = 0; r['speed']['sustained_tok_s'] = 500
    assert grade(r)['no_think']['overall'] == 0, 'speed alone earns nothing'
    assert grade({}) == {} and grade({'speed': {'sustained_tok_s': 50}}) == {}, 'no tasks, no grade'
    print('selftest OK')

# ---------------------------------------------------------------- run

def main():
    ap = argparse.ArgumentParser(description='Benchmark for local models served by Ollama.')
    ap.add_argument('models', nargs='*', help='default: the ones in opencode.jsonc; model@N sets its repetitions')
    ap.add_argument('--scenario', help='ideal, or a + combination of: ' + ', '.join(COMPONENTS))
    ap.add_argument('--level', choices=sorted(LEVELS), help='quick (default) or full')
    ap.add_argument('--watts', type=int, help='power of the connected charger (130, 90...)')
    ap.add_argument('--profile', help='BIOS thermal profile (ultra, optimized...); cannot be read unprivileged, so it is declared')
    ap.add_argument('--reps', type=int)
    ap.add_argument('--reps-simple', type=int)
    ap.add_argument('--reps-speed', type=int)
    ap.add_argument('--reps-agent', type=int)
    ap.add_argument('--sections')
    ap.add_argument('--timeout', type=int, default=900)
    ap.add_argument('--pause', type=int, default=120)
    ap.add_argument('--out')
    ap.add_argument('--plain', action='store_true', help='plain log lines instead of the progress panel')
    ap.add_argument('--unsafe-exec', action='store_true', help='run code written by the models without a sandbox when none is available')
    ap.add_argument('--smoke', action='store_true', help='minimal run to check the script; not a measurement')
    ap.add_argument('--check', action='store_true', help='only show conditions, warnings and estimated duration')
    ap.add_argument('--resume', metavar='JSON', help='continue an interrupted run, skipping what is already measured')
    ap.add_argument('--summary', action='store_true', help='write report.adoc (and the PDFs) with every saved run')
    ap.add_argument('--selftest', action='store_true', help='check the script helpers; needs no Ollama')
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    SANDBOX['unsafe'] = a.unsafe_exec
    isolated = sandbox_ready()
    if a.selftest:
        SANDBOX['unsafe'] = True  # only the script's own reference answers run here
        return selftest()
    if a.summary:
        return summary()
    prev = json.load(open(a.resume, encoding='utf-8')) if a.resume else None
    if prev:
        if 'env' not in prev:
            ap.error('that file was written by an older version of the script and cannot be resumed')
        e = prev['env']
        if e.get('bench_version') != VERSION:
            ap.error(f"that run was made with version {e.get('bench_version', '1.0')} of the benchmark; this is {VERSION}")
        a.scenario = e['scenario']; a.level = e['level']; a.smoke = e['smoke']; a.sections = ','.join(e['sections'])
        a.watts = a.watts or e.get('watts_declared'); a.profile = a.profile or e.get('thermal_profile_declared')
        a.reps = e['reps']; a.reps_simple = e['reps_simple']; a.reps_speed = e['reps_speed']; a.reps_agent = e['reps_agent']
        a.models = a.models or [m + '@' + str(r.get('reps', e['reps'])) for m, r in prev['models'].items()]
    if not a.scenario:
        ap.error('--scenario is required')
    declared = set(a.scenario.lower().split('+')) - {'ideal'}
    if not declared <= set(COMPONENTS) or ('ideal' in a.scenario.lower() and declared):
        ap.error('invalid scenario: use ideal, or a + combination of ' + ', '.join(COMPONENTS))
    if 'firefoxwsl' in declared:
        declared.add('wsl')
    a.scenario = '+'.join(sorted(declared, key=COMPONENTS.index)) or 'ideal'
    a.level = a.level or 'quick'
    level = LEVELS[a.level]
    for k in ('reps', 'reps_simple', 'reps_speed', 'reps_agent'):
        if getattr(a, k) is None:
            setattr(a, k, level[k])
    a.thinking = level['thinking'] and not a.smoke
    sections = set((a.sections or level['sections']).split(','))
    unknown = sections - set(ALL.split(',')) - {'opencode'}
    if unknown:
        ap.error('unknown sections: ' + ', '.join(sorted(unknown)))
    if a.smoke:
        a.reps_speed = a.reps_agent = 1
    a.sustained_tokens = 200 if a.smoke else 1500
    a.context_targets = (15000,) if a.smoke else CONTEXT_TARGETS
    modes = MODES if a.thinking else MODES[:1]

    if a.out:
        out = os.path.abspath(a.out)
    elif WIN:
        out = os.path.join(HERE, 'Windows')
    else:
        ident = next((l.split('=', 1)[1].strip().strip('"') for l in open('/etc/os-release') if l.startswith('ID=')), 'linux') if os.path.exists('/etc/os-release') else 'linux'
        out = os.path.join(HERE, {'arch': 'ArchLinux'}.get(ident, ident.capitalize()))
    if prev:
        out = os.path.dirname(os.path.abspath(a.resume))
    run = prev['run'] if prev else time.strftime('%Y%m%d-%H%M') + '-' + a.scenario + '-' + a.level + ('-smoke' if a.smoke else '')
    flog = None
    if not a.check:
        os.makedirs(os.path.join(out, 'answers', run), exist_ok=True)
        flog = open(os.path.join(out, run + '.log'), 'a', encoding='utf-8')

    # conditions of the run
    apps = apps_gb()
    heavy = {k: v for k, v in apps.items() if v >= 0.3 or k == 'firefoxwsl'}  # below that they are background leftovers
    g0 = gpu(['name', 'enforced.power.limit', 'power.max_limit', 'memory.total']) or gpu(['name', 'memory.total']) or {}
    try:
        loaded = [m['name'] for m in api('/api/ps').get('models', [])]
    except Exception as e:
        sys.exit('No answer from Ollama at ' + BASE + ': ' + str(e))
    plugged, bat_pct = power()
    env = {'date': time.strftime('%Y-%m-%d %H:%M'), 'system': platform.platform(), 'python': platform.python_version(),
           'bench_version': VERSION, 'ollama': api('/api/version').get('version'), 'opencode': (sh([shutil.which('opencode'), '--version']).strip() or None) if shutil.which('opencode') else None,
           'scenario': a.scenario, 'level': a.level, 'watts_declared': a.watts, 'thermal_profile_declared': a.profile, 'plugged_in': plugged, 'battery_pct': bat_pct,
           'ram_free_gb': ram_free_gb(), 'apps_gb': apps, 'gpu': g0.get('name'),
           'gpu_limit_w': num(g0.get('enforced.power.limit')), 'gpu_limit_max_w': num(g0.get('power.max_limit')), 'gpu_memory_mb': num(g0.get('memory.total')),
           'sections': sorted(sections), 'sandbox': 'bwrap' if isolated else 'none', 'thinking_modes': a.thinking, 'reps': a.reps, 'reps_simple': a.reps_simple, 'reps_speed': a.reps_speed,
           'reps_agent': a.reps_agent, 'timeout_s': a.timeout, 'smoke': a.smoke}
    warnings = []
    on_battery = 'battery' in declared
    if on_battery and plugged:
        warnings.append('Battery scenario, but the machine is plugged in.')
    if not on_battery:
        if plugged is False:
            warnings.append('The machine is on battery and it was not declared: the speeds are not valid as a measurement on the charger.')
        if not a.watts:
            warnings.append('The power of the charger was not declared (--watts).')
        elif a.watts < 130:
            warnings.append(f'{a.watts} W charger: below 130 W the machine throttles CPU and GPU.')
    missing = sorted(declared - {'battery'} - set(apps))
    extra = {k: v for k, v in heavy.items() if k not in declared}
    if missing:
        warnings.append(f'Scenario {a.scenario}, but this is not open: ' + ', '.join(missing))
    if extra:
        warnings.append(f'Scenario {a.scenario}, but this is open too: ' + ', '.join(f'{k} ({v} GB)' for k, v in extra.items()))
    blocked = sorted(sections & EXECUTES) if not isolated and not a.unsafe_exec else []
    if blocked:
        warnings.append('No sandbox (bubblewrap) here, so nothing written by a model is run; sections skipped: ' + ', '.join(blocked) + '. --unsafe-exec runs them unprotected.')
        sections -= EXECUTES
    elif not isolated and sections & EXECUTES:
        warnings.append('--unsafe-exec: code written by the models runs on this machine WITHOUT a sandbox.')
    if 'scripting' in sections and not shutil.which('bash'):
        warnings.append('The scripting section needs bash; skipped.')
        sections.discard('scripting')
    if 'opencode' in sections:
        warnings.append('The opencode section lets the real opencode run whatever commands the model decides, outside any sandbox.')
    if 'opencode' in sections and not shutil.which('opencode'):
        warnings.append('The opencode section was requested, but opencode is not installed; skipped.')
        sections.discard('opencode')
    if loaded:
        warnings.append('Models were loaded in Ollama at the start; unloading them: ' + ', '.join(loaded))
        if not a.check:
            for m in loaded:
                unload(m)
            time.sleep(5)
    env['sections'] = sorted(sections)
    if a.smoke:
        warnings.append('Smoke run: not a valid measurement.')
    # models and the repetitions of each
    plan = []
    for m in a.models or default_models():
        name, _, r = m.rpartition('@') if re.search(r'@\d+$', m) else (m, '', '')
        plan.append((name, int(r) if r else a.reps))
    if not plan:
        sys.exit('No models were given and they could not be read from opencode.jsonc.')

    ui = (RichProgress if Live else Progress)(ansi_terminal() and not a.plain and not a.check, f'llm-local-bench {VERSION}  {run}  |  Ollama {env["ollama"]}  |  {platform.system()}',
                  f'scenario {a.scenario}  |  level {a.level}{" (smoke)" if a.smoke else ""}  |  charger {a.watts or "?"} W  |  sections: {", ".join(sorted(sections))}',
                  a.pause, known_speeds())
    for model, reps_model in plan:
        ui.add_model(model, plan_units(sections, a, reps_model))

    def log(*x):
        s = ' '.join(str(i) for i in x)
        ui.log(s)
        if flog:
            flog.write(s + '\n'); flog.flush()

    log(('RESUME ' if prev else 'RUN ') + run, '| bench', VERSION, '|', env['system'], '| Ollama', env['ollama'], '| level', a.level, '| sections:', ', '.join(sorted(sections)))
    log('models:', ', '.join(f'{m} (x{r})' for m, r in plan))
    log('RAM free', env['ram_free_gb'], 'GB | plugged in', plugged, f'| battery {bat_pct} % | charger', a.watts, 'W | profile', a.profile or 'not declared', '| GPU', env['gpu'], 'limit', env['gpu_limit_w'], 'W | open', apps or 'nothing')
    for x in warnings:
        log('WARNING:', x)
    if a.check:
        log(f'ESTIMATE: about {hms(ui.left_all(time.time()))} (rough; it improves once each model has been measured here)')
        log('CHECK:', 'no warnings, ready to measure' if not warnings else f'{len(warnings)} warning(s)')
        return
    if prev:
        result = prev
        result.setdefault('resumes', []).append({'env': env, 'warnings': warnings})
    else:
        result = {'run': run, 'env': env, 'warnings': warnings, 'models': {}}
    fjson = os.path.join(out, run + '.json')

    def save():
        with open(fjson, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=1)

    def dump(model, name, text):
        label = re.sub(r'[^\w.-]', '_', model)
        with open(os.path.join(out, 'answers', run, f'{label}-{name}.txt'), 'w', encoding='utf-8') as f:
            f.write(text)

    ui.start()
    try:
        for n_model, (model, reps_model) in enumerate(plan):
            if n_model:
                log(f'\n(cooling down {a.pause} s)'); ui.wait(a.pause, 'cooling down before the next model')
            log(f'\n===== {model} =====')
            res = result['models'].setdefault(model, {'warnings': []})
            res['reps'] = reps_model; res.pop('error', None)
            sampler = Sampler(); sampler.start(); ui.sampler = sampler
            ui.begin(model)
            t_model = time.time(); mwh0 = battery_mwh() if on_battery else None
            try:
                # load and memory split
                ram0 = ram_free_gb(); t = time.time()
                chat(model, [{'role': 'user', 'content': 'Say only: ready'}], False, 16, a.timeout)
                res['load_s'] = round(time.time() - t, 1)
                ps = [m for m in api('/api/ps').get('models', []) if model in (m.get('name'), m.get('model'))]
                if ps:
                    m = ps[0]
                    res.update(loaded_size_gb=round(m['size'] / 1e9, 1), on_gpu_gb=round(m.get('size_vram', 0) / 1e9, 1),
                               gpu_pct=round(100 * m.get('size_vram', 0) / m['size']) if m.get('size') else None, model_context=m.get('context_length'))
                res['ram_before_gb'] = ram0; res['ram_loaded_gb'] = ram_free_gb(); res['ollama_ram_gb'] = ollama_ram_gb()[0]
                log('load', res['load_s'], 's | on GPU according to Ollama', res.get('gpu_pct'), '% | ctx', res.get('model_context'), '| Ollama uses', res['ollama_ram_gb'], 'GB of RAM | RAM free', res['ram_loaded_gb'], 'GB')
                ui.advance(UNITS['load'])

                if 'speed' in sections and 'speed' in res:
                    ui.advance(a.reps_speed * (UNITS['burst'] + a.sustained_tokens) + UNITS['read'], False)
                elif 'speed' in sections:
                    bursts, sus = [], []
                    for i in range(a.reps_speed):
                        ui.where = f'speed {i + 1}/{a.reps_speed}: burst'
                        r = chat(model, [{'role': 'user', 'content': BURST}], False, 350, a.timeout)
                        bursts.append(rate(r['tokens'], r['ns']))
                        # sustained: the figure that is felt while working; the first third is compared with the last
                        ui.where = f'speed {i + 1}/{a.reps_speed}: sustained'
                        r = chat(model, [{'role': 'user', 'content': SUSTAINED}], False, a.sustained_tokens, a.timeout)
                        mk = r['marks']; n = len(mk) // 3
                        sus.append({'tok_s': rate(r['tokens'], r['ns']), 'tokens': r['tokens'], 'timed_out': r['timed_out'],
                                    'start': round(n / (mk[n] - mk[0]), 1) if n > 5 else None, 'end': round(n / (mk[-1] - mk[-n - 1]), 1) if n > 5 else None})
                        log(f"  [speed {i + 1}/{a.reps_speed}] burst {bursts[-1]} tok/s | sustained {sus[-1]['tok_s']} tok/s (start {sus[-1]['start']}, end {sus[-1]['end']})")
                        ui.advance(UNITS['burst'] + a.sustained_tokens)
                    # the first line changes on every run so that Ollama does not reuse a prompt it has already read
                    ui.where = 'speed: reading a long prompt'
                    r = chat(model, [{'role': 'user', 'content': f'# file {random.randint(10**8, 10**9)}\n' + '\n'.join(LINES[:420]) + '\n\nSummarize in one sentence what this file does.'}], False, 40, a.timeout)
                    ts = [x['tok_s'] for x in sus if x['tok_s'] is not None]
                    res['speed'] = v = {'burst_tok_s': median(bursts), 'bursts': bursts, 'sustained_tok_s': median(ts), 'sustained_min': min(ts, default=None),
                                        'sustained_max': max(ts, default=None), 'sustained_start_tok_s': median([x['start'] for x in sus]),
                                        'sustained_end_tok_s': median([x['end'] for x in sus]), 'sustained': sus,
                                        'read_tokens': r['tokens_in'], 'read_tok_s': rate(r['tokens_in'], r['ns_in']), 'read_s': round(r['ns_in'] / 1e9, 1)}
                    log(f"speed (median of {a.reps_speed}): burst {v['burst_tok_s']} tok/s | sustained {v['sustained_tok_s']} tok/s ({v['sustained_min']}-{v['sustained_max']}; start {v['sustained_start_tok_s']}, end {v['sustained_end_tok_s']}) | read {v['read_tokens']} tok at {v['read_tok_s']} tok/s")
                    ui.advance(UNITS['read']); ui.m[model]['tok_s'] = v['sustained_tok_s'] or ui.m[model]['tok_s']
                    ui.scores['speed'] = f"{v['sustained_tok_s']} tok/s"
                    save()

                if 'context' in sections and 'context' in res:
                    ui.advance(sum(t // 12 for t in a.context_targets), False)
                elif 'context' in sections:
                    res['context'] = ctx = []
                    for target in a.context_targets:
                        if (res.get('model_context') or 0) < target + 2000:
                            log(f'  [context {target}] skipped: the model is loaded with a context of {res.get("model_context")}')
                            ui.advance(target // 12, False)
                            continue
                        ui.where = f'context: {target} tokens'
                        text, values = long_context(target)
                        r = chat(model, [{'role': 'user', 'content': text}], False, 80, a.timeout)
                        seen = re.findall(r'\d{4}', r['content'])
                        x = {'target': target, 'tokens': r['tokens_in'], 'read_tok_s': rate(r['tokens_in'], r['ns_in']),
                             'read_s': round(r['ns_in'] / 1e9, 1), 'gen_tok_s': rate(r['tokens'], r['ns']), 'ok': seen[:3] == values,
                             'recalled': sum(1 for v in values if v in seen), 'timed_out': r['timed_out'], 'truncated': r['tokens_in'] < 0.8 * target}
                        ctx.append(x)
                        dump(model, f'context-{target}', 'expected: ' + ', '.join(values) + '\n=== ANSWER ===\n' + r['content'])
                        log(f"  [context {target}] {x['tokens']} tok read in {x['read_s']} s ({x['read_tok_s']} tok/s) | generates at {x['gen_tok_s']} tok/s | recalls {x['recalled']}/3"
                            + (' | TRUNCATED' if x['truncated'] else '') + (' | timed out' if x['timed_out'] else ''))
                        ui.advance(target // 12); ui.scores['context'] = f"{sum(1 for c in ctx if c['ok'])}/{len(ctx)}"
                        save()

                if 'technical' in sections:
                    questions = TECHNICAL[:2] if a.smoke else TECHNICAL
                    res.setdefault('technical', {})
                    for n_mode, (mode, think) in enumerate(modes):
                        tot = res['technical'].setdefault(mode, {'passed': 0, 'of': len(questions), 'timed_out': 0, 'seconds': 0, 'tokens': 0, 'detail': []})
                        done = {x['question'] for x in tot['detail']}
                        key = 'technical' + ('+think' if think else '')
                        for name, question, patterns, _, _ in questions:
                            if name in done:
                                ui.advance(UNITS['technical'][n_mode], False)
                                continue
                            ui.where = f"technical{', thinking' if think else ''}: {name}"
                            try:
                                # when thinking, the reasoning spends from the same budget as the answer
                                r = chat(model, [{'role': 'user', 'content': question + TECH_SUFFIX}], think, 4000 if think else 400, a.timeout)
                                answer = STRAY.sub('', r['content']).strip(); ok = tech_ok(answer, patterns)
                                tot['timed_out'] += r['timed_out']; tot['seconds'] = round(tot['seconds'] + r['seconds'], 1); tot['tokens'] += r['tokens']
                            except Exception as e:
                                ok, answer = False, 'error: ' + repr(e)[:150]
                            tot['passed'] += ok; tot['detail'].append({'question': name, 'ok': ok, 'answer': answer[:300]})
                            log(f"  [technical {mode}] {name}: {'OK' if ok else 'FAIL'} -> {' '.join(answer.split())[:90]}")
                            ui.advance(UNITS['technical'][n_mode]); ui.scores[key] = f"{tot['passed']}/{len(tot['detail'])}"
                            save()
                        log(f"  TOTAL technical {mode}: {tot['passed']}/{tot['of']} | {tot['timed_out']} timed out | {tot['seconds']:.0f} s | {tot['tokens']} tok")

                if 'scripting' in sections:
                    tasks = dict(list(SCRIPTING.items())[:1]) if a.smoke else SCRIPTING
                    res.setdefault('scripting', {})
                    for n_mode, (mode, think) in enumerate(modes):
                        tot = res['scripting'].setdefault(mode, {'passed': 0, 'of': len(tasks), 'no_answer': 0, 'timed_out': 0, 'seconds': 0, 'tokens': 0, 'detail': []})
                        done = {x['task'] for x in tot['detail']}
                        key = 'scripting' + ('+think' if think else '')
                        for name, (prompt, files, verify, _) in tasks.items():
                            if name in done:
                                ui.advance(UNITS['scripting'][n_mode], False)
                                continue
                            ui.where = f"scripting{', thinking' if think else ''}: {name}"
                            ok = False; sec = tok = 0
                            try:
                                r = chat(model, [{'role': 'user', 'content': prompt + SH_SUFFIX}], think, 8000 if think else 3000, a.timeout)
                                sec, tok = r['seconds'], r['tokens']
                                dump(model, f'scripting-{mode}-{name}', '=== REASONING ===\n' + r['reasoning'] + '\n=== ANSWER ===\n' + r['content'])
                                if r['timed_out']:
                                    what = f'timed out ({a.timeout} s)'; tot['timed_out'] += 1
                                elif not r['content'].strip():
                                    what = 'no answer (ran out of tokens)'; tot['no_answer'] += 1
                                else:
                                    ok, what = check_script(extract(r['content']), files, verify)
                            except Exception as e:
                                what = 'error: ' + repr(e)[:150]
                            tot['passed'] += ok; tot['seconds'] = round(tot['seconds'] + sec, 1); tot['tokens'] += tok
                            tot['detail'].append({'task': name, 'ok': ok, 'seconds': sec, 'tokens': tok, 'result': what[:400]})
                            log(f"  [scripting {mode}] {name}: {'OK' if ok else 'FAIL'} {sec:.0f} s, {tok} tok" + ('' if ok else ' -> ' + what[:110]))
                            ui.advance(UNITS['scripting'][n_mode]); ui.scores[key] = f"{tot['passed']}/{len(tot['detail'])}"
                            save()
                        log(f"  TOTAL scripting {mode}: {tot['passed']}/{tot['of']} | {tot['no_answer']} no answer | {tot['timed_out']} timed out | {tot['seconds']:.0f} s | {tot['tokens']} tok")

                for section, tasks, reps, budgets, retry in (('simple', SIMPLE, a.reps_simple, (3000, 8000), False),
                                                             ('medium', MEDIUM, reps_model, (8000, 16000), True)):
                    if section not in sections:
                        continue
                    if a.smoke:
                        tasks = dict(list(tasks.items())[:1]); reps = 1
                    res.setdefault(section, {})
                    for n_mode, (mode, think) in enumerate(modes):
                        tot = res[section].setdefault(mode, {'first': 0, 'retry': 0, 'no_answer': 0, 'timed_out': 0, 'of': len(tasks) * reps, 'seconds': 0, 'tokens': 0, 'detail': []})
                        done = {(x['task'], x['rep']) for x in tot['detail']}
                        key = section + ('+think' if think else '')
                        for name, (prompt, test) in tasks.items():
                            for i in range(reps):
                                if (name, i) in done:
                                    ui.advance(UNITS[section][n_mode], False)
                                    continue
                                ui.where = f"{section}{', thinking' if think else ''}: {name}" + (f' (rep {i + 1}/{reps})' if reps > 1 else '')
                                msgs = [{'role': 'user', 'content': prompt + (SUFFIX if retry else '')}]
                                sec = tok = 0; ok = False; err = ''; tries = 0; stray = False
                                try:
                                    for attempt in ((1, 2) if retry else (1,)):
                                        # when thinking, the reasoning spends from the same budget as the answer
                                        r = chat(model, msgs, think, budgets[1] if think else budgets[0], a.timeout)
                                        tries = attempt; sec += r['seconds']; tok += r['tokens']; stray = stray or bool(STRAY.search(r['content']))
                                        dump(model, f'{section}-{mode}-{name}-{i}-attempt{attempt}', '=== REASONING ===\n' + r['reasoning'] + '\n=== ANSWER ===\n' + r['content'])
                                        if r['timed_out']:
                                            err = f'timed out ({a.timeout} s)'; tot['timed_out'] += 1
                                            break
                                        if not r['content'].strip():
                                            err = 'no answer (ran out of tokens)'; tot['no_answer'] += 1
                                            break
                                        ok, err = check_code(extract(r['content'], SYMBOLS.get(name, name)), test)
                                        if ok:
                                            break
                                        msgs += [{'role': 'assistant', 'content': r['content']},
                                                 {'role': 'user', 'content': 'Running the tests fails with:\n' + err + '\n\nFix the code.' + SUFFIX}]
                                except urllib.error.HTTPError as e:
                                    err = 'Ollama error: ' + e.read().decode('utf-8', 'ignore')[:150]
                                except Exception as e:
                                    err = 'error: ' + repr(e)[:150]
                                tot['first'] += ok and tries == 1; tot['retry'] += ok and tries == 2
                                tot['seconds'] = round(tot['seconds'] + sec, 1); tot['tokens'] += tok
                                status = 'OK' if ok and tries == 1 else 'OK after retry' if ok else 'FAIL'
                                tot['detail'].append({'task': name, 'rep': i, 'status': status, 'seconds': round(sec, 1), 'tokens': tok, 'error': '' if ok else err, 'stray_symbols': stray})
                                log(f"  [{section} {mode}] {name}: {status} {sec:.0f} s, {tok} tok" + ('' if ok else ' -> ' + (err.splitlines() or ['?'])[-1][:110]))
                                ui.advance(UNITS[section][n_mode]); ui.scores[key] = f"{tot['first'] + tot['retry']}/{len(tot['detail'])}"
                                save()
                        ui.scores[key] = f"{tot['first'] + tot['retry']}/{tot['of']}"
                        log(f"  TOTAL {section} {mode}: {tot['first']}/{tot['of']} first try" + (f" | {tot['first'] + tot['retry']}/{tot['of']} with retry" if retry else '')
                            + f" | {tot['no_answer']} no answer | {tot['timed_out']} timed out | {tot['seconds']:.0f} s | {tot['tokens']} tok")

                if 'tools' in sections and len((res.get('tools') or {}).get('detail', [])) >= len(TOOL_CASES):
                    ui.advance(UNITS['tools'] * len(TOOL_CASES), False)
                elif 'tools' in sections:
                    h = {'passed': 0, 'of': len(TOOL_CASES), 'detail': []}
                    res['tools'] = h
                    for name, prompt, verify in TOOL_CASES:
                        ui.where = f'tools: {name}'
                        try:
                            r = chat(model, [{'role': 'user', 'content': prompt}], False, 1500, a.timeout, TOOLS)
                            ok = bool(verify(r['calls']))
                            det = [(c['function']['name'], c['function'].get('arguments')) for c in r['calls']]
                        except Exception as e:
                            ok, det = False, 'error: ' + repr(e)[:150]
                        h['passed'] += ok; h['detail'].append({'case': name, 'ok': ok, 'calls': det})
                        log(f"  [tools] {name}: {'OK' if ok else 'FAIL'} {det}")
                        ui.advance(UNITS['tools']); ui.scores['tools'] = f"{h['passed']}/{len(h['detail'])}"
                    save()

                for section in ('agent', 'opencode'):
                    if section not in sections:
                        continue
                    res.setdefault(section, {})
                    # opencode is only measured in its working mode, without thinking
                    for n_mode, (mode, think) in enumerate(modes[:1] if section == 'opencode' else modes):
                        tot = res[section].setdefault(mode, {'passed': 0, 'of': len(AGENT_CASES) * a.reps_agent, 'seconds': 0, 'tokens': 0, 'steps': 0, 'detail': []})
                        done = {(x['case'], x['rep']) for x in tot['detail']}
                        key = section + ('+think' if think else '')
                        for name, (files, prompt, verify) in AGENT_CASES.items():
                            for i in range(a.reps_agent):
                                if (name, i) in done:
                                    ui.advance(UNITS[section][n_mode], False)
                                    continue
                                ui.where = f"{section}{', thinking' if think else ''}: {name}" + (f' (rep {i + 1}/{a.reps_agent})' if a.reps_agent > 1 else '')
                                try:
                                    if section == 'agent':
                                        fs, r = agent_job(model, think, files, prompt, a.timeout)
                                        dump(model, f'agent-{mode}-{name}-{i}', json.dumps(r.pop('messages'), ensure_ascii=False, indent=1))
                                    else:
                                        fs, r = opencode_job(model, files, prompt, a.timeout)
                                        dump(model, f'opencode-{name}-{i}', r.pop('output'))
                                    ok = bool(verify(fs, r['final']))
                                except Exception as e:
                                    ok = False; r = {'steps': 0, 'calls': 0, 'seconds': 0, 'tokens': 0, 'reason': 'error: ' + repr(e)[:150]}
                                tot['passed'] += ok; tot['seconds'] = round(tot['seconds'] + r['seconds'], 1); tot['tokens'] += r['tokens']; tot['steps'] += r['steps']
                                tot['detail'].append({'case': name, 'rep': i, 'ok': ok, 'steps': r['steps'], 'calls': r['calls'], 'seconds': r['seconds'], 'tokens': r['tokens'], 'reason': r['reason']})
                                log(f"  [{section} {mode}] {name}: {'OK' if ok else 'FAIL'} {r['seconds']:.0f} s, {r['steps']} steps, {r['calls']} calls, {r['tokens']} tok ({r['reason']})")
                                ui.advance(UNITS[section][n_mode]); ui.scores[key] = f"{tot['passed']}/{len(tot['detail'])}"
                                save()
                        log(f"  TOTAL {section} {mode}: {tot['passed']}/{tot['of']} | {tot['seconds']:.0f} s | {tot['steps']} steps | {tot['tokens']} tok")
            except Exception as e:
                res['error'] = repr(e)[:300]
                log('ERROR', res['error'])
            finally:
                ui.where = 'unloading the model'
                sampler.stop.set(); sampler.join(timeout=30)
                c = sampler.summary()
                # how long this model took; across scenarios, with the same level, this is a result in itself
                res['total_s'] = round(res.get('total_s', 0) + time.time() - t_model)
                if 'conditions' in res:  # resumed run: the ones of the first stretch are kept
                    res.setdefault('conditions_resumed', []).append(c)
                else:
                    res['conditions'] = c
                if on_battery:
                    mwh1 = battery_mwh(); hours = (time.time() - t_model) / 3600; _, pct1 = power()
                    res['battery'] = {'pct_start': bat_pct, 'pct_end': pct1, 'minutes': round(hours * 60, 1),
                                      'watts': round((mwh0 - mwh1) / 1000 / hours, 1) if mwh0 and mwh1 and hours > 0 else None}
                    log(f"battery: {bat_pct} % -> {pct1} % in {res['battery']['minutes']} min, {res['battery']['watts']} W on average")
                    bat_pct = pct1
                # provisional threshold, to calibrate with the first runs: cap active and the GPU far from its limit while working
                lim = env.get('gpu_limit_w')
                if (c.get('gpu_cap_busy_pct') or 0) > 25 and lim and c.get('gpu_w_busy') is not None and c['gpu_w_busy'] < 0.7 * lim:
                    res['warnings'].append(f"GPU possibly throttled: while working it draws {c['gpu_w_busy']} W of {lim:.0f} W with the power cap active; the speeds may not be valid.")
                if c.get('ram_min_gb') is not None and c['ram_min_gb'] < 0.5:
                    res['warnings'].append(f"RAM at the limit: only {c['ram_min_gb']} GB were left free at some point.")
                if not on_battery and power()[0] is False:
                    res['warnings'].append('The machine switched to battery during the measurement.')
                log(f"conditions: GPU {c['gpu_w_mean']} W on average (max {c['gpu_w_max']}), {c['gpu_util_mean']} % used, {c['gpu_temp_max']} C, {c['gpu_w_busy']} W while working with the cap active {c['gpu_cap_busy_pct']} % of the time | "
                    f"CPU {c['cpu_freq_start']} -> {c['cpu_freq_end']} {c['cpu_freq_unit']}, {c['cpu_w_start']} -> {c['cpu_w_end']} W, lowest limit {c['cpu_limit_min_pct']} %, {c['cpu_temp_max']} C | RAM min {c['ram_min_gb']} GB, Ollama up to {c['ollama_ram_max_gb']} GB")
                for x in res['warnings']:
                    log('WARNING:', x)
                res['grade'] = gr = grade(res)
                log(f"time for {model}: {hms(res['total_s'])}")
                for mode, x in gr.items():
                    log(f"grade {mode}: {x['overall']}/10 (quality {x['quality']}/100, speed {x['speed']}/100, tasks in {hms(x['seconds'])})")
                ui.m[model]['grade'] = ' / '.join(str(x['overall']) for x in gr.values()) or None
                unload(model); time.sleep(4)
                ui.end(model)
                save()
        log('\nEND |', os.path.relpath(fjson, HERE))  # relative: the logs are published and must not carry the home folder
    except KeyboardInterrupt:
        log(f'\nINTERRUPTED | continue with: python bench.py --resume "{fjson}"')
    finally:
        ui.close()


if __name__ == '__main__':
    main()
