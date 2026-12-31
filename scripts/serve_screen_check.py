#!/usr/bin/env python3
"""Start `hf2q serve` in a real terminal, as a person does, and print what the screen shows.

serve_screen_check.py MODEL [SERVE OPTIONS]      HF2Q_BIN names the program, PORT the port (8099)

Prints the screen after the start, with one agent reading and writing, with four agents, after a client
left, and what is left in the terminal after Ctrl-C. LOOK AT IT: a person judges it. Exit 1 when
a screen is missing, no request or slot is shown, a count is wrong, or the server does not end.
Do this for every model family before a release; the screen must not depend on the model.
"""
import json, os, pty, re, select, signal, struct, fcntl, subprocess, sys, tempfile, termios, threading, time, urllib.request

model, options = sys.argv[1], sys.argv[2:]
port = int(os.environ.get('PORT', '8099'))
url = f'http://127.0.0.1:{port}/v1/'
program = os.environ.get('HF2Q_BIN', 'hf2q')
STUCK = 600
faults, seen = [], bytearray()


def fault(text):
    faults.append(text)
    print('FAULT:', text, flush=True)


def plain(raw):
    text = raw.decode('utf-8', 'replace')
    return re.sub(r'\x1b\[[0-9;?]*[ -/]*[@-~]', '', text)


def screen():
    """The newest complete frame of the live screen, or nothing."""
    frames = bytes(seen).split(b'\x1b[H\x1b[2J')
    return plain(frames[-2]).replace('\r', '') if len(frames) > 2 else ''


def show(title, text):
    print(f'\n===== {title}\n{text.rstrip()}', flush=True)


def ask(text, tokens, leave_after=None):
    body = dict(model=name, messages=[dict(role='user', content=text)], temperature=0, max_tokens=tokens, stream=True)
    request = urllib.request.Request(url + 'chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=STUCK) as reply:
        for count, _ in enumerate(reply):
            if leave_after and count > leave_after:
                return


def watch(jobs):
    """Run the jobs at once; return the screens that show the most requests reading and writing."""
    threads = [threading.Thread(target=ask, args=job) for job in jobs]
    best = {'prefill': '', 'decode': ''}
    for thread in threads:
        thread.start()
    while any(thread.is_alive() for thread in threads):
        now = screen()
        for phase in best:
            if len(re.findall(rf'^s\d+ +{phase}', now, re.M)) >= max(1, len(re.findall(rf'^s\d+ +{phase}', best[phase], re.M))):
                best[phase] = now
        time.sleep(.05)
    return best


def total(kind):
    found = re.search(rf'{kind} (\d+)', screen())
    return int(found[1]) if found else -1


state = tempfile.mkdtemp()
main, side = pty.openpty()
fcntl.ioctl(side, termios.TIOCSWINSZ, struct.pack('HHHH', 40, 140, 0, 0))
env = {k: v for k, v in os.environ.items() if k != 'CI'}
server = subprocess.Popen([program, 'serve', '--model', model, '--port', str(port), '--state-root', state, *options],
                          stdin=side, stdout=side, stderr=side, env=dict(env, TERM='xterm-256color'), start_new_session=True)
os.close(side)


def read():
    while True:
        try:
            data = os.read(main, 65536)
        except OSError:
            return
        if not data:
            return
        seen.extend(data)


threading.Thread(target=read, daemon=True).start()
try:
    started, name = time.time(), None
    while name is None:
        if server.poll() is not None or time.time() - started > STUCK:
            time.sleep(.5)
            show('the start failed', plain(bytes(seen))[-1500:].replace('\r', '\n'))
            sys.exit(1)
        try:
            name = json.load(urllib.request.urlopen(url + 'models', timeout=3))['data'][0]['id']
        except OSError:
            time.sleep(.3)
    time.sleep(1.5)
    before = bytes(seen).split(b'\x1b[?1049h')[0]
    # The loading row is drawn over itself: show what a person ends up with, and the stages it went through.
    lines = [line.split('\r')[-1] if '\r' in line.rstrip('\r') else line for line in plain(before).split('\n')]
    show('in the terminal before the live screen', '\n'.join(line.rstrip() for line in lines if line.strip()))
    if not screen():
        fault('no live screen')
    else:
        show('idle', screen())
        if '● ready' not in screen():
            fault('the live screen does not say that it is ready')
        story = ' '.join(f'Line {i}: the harbour master counted {i * 7} boats.' for i in range(700))
        found = watch([(story + '\nTell a long story about this harbour.', 300)])
        show('one agent, reading', found['prefill'])
        show('one agent, writing', found['decode'])
        if not found['prefill'] or not found['decode']:
            fault('one agent: reading or writing was never shown')
        found = watch([(f'Agent {i}. ' + story + '\nTell a long story about this harbour.', 300) for i in range(4)])
        show('four agents, reading', found['prefill'])
        show('four agents, writing', found['decode'])
        ask('Count from one to a thousand in words.', 2000, leave_after=20)
        time.sleep(2)
        show('after a client left', screen())
        for kind, right in (('requests', 6), ('done', 5), ('cancelled', 1), ('failed', 0)):
            if total(kind) != right:
                fault(f'{kind}: {total(kind)} instead of {right}')
        for frame in bytes(seen).split(b'\x1b[H\x1b[2J')[1:-1]:
            stray = plain(frame).replace('\r', '').split('Ctrl-C shuts down cleanly', 1)
            if len(stray) == 2 and stray[1].strip():
                fault('text written over the live screen: ' + stray[1].strip()[:200])
                break
    if 'Ready: http' not in plain(before):
        fault('the address is not left in the terminal')
    mark = len(seen)
    os.killpg(server.pid, signal.SIGINT)
    try:
        server.wait(60)
    except subprocess.TimeoutExpired:
        fault('the server did not end after Ctrl-C')
    time.sleep(.5)
    rest = bytes(seen[mark:])
    if b'\x1b[?1049h' in seen and b'\x1b[?1049l' not in rest:
        fault('the terminal was not restored')
    show('left in the terminal after Ctrl-C', plain(rest.split(b'\x1b[?1049l')[-1]))
finally:
    if server.poll() is None:
        os.killpg(server.pid, signal.SIGKILL)
print('\nfaults: ' + ('; '.join(faults) or 'none'))
sys.exit(bool(faults))
