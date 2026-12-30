"""Layers that wait in RAM, without a card: a made-up trunk file, and a card whose two streams run in any order that their events allow.
python tests/test_trunk.py FOLDER"""
import contextlib, json, os, random, struct, sys, threading, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from engine import files, trunk as T

random.seed(1)
path, at, blobs, header = os.path.join(sys.argv[1], "trunk.safetensors"), 0, [], {}
for i in range(40):
    big = 13 if i in (0, 1, 38, 39) else 4
    for name, n in (("a", big * 100_000 + random.randrange(99)), ("b", 4 * random.randrange(1, 9000)), ("c", 4)):
        shape = [n] if name == "a" else [n // 4]
        header[f"block.layers.{i}.{name}"] = dict(dtype="I8" if name == "a" else "F32", shape=shape, data_offsets=[at, at + n])
        blobs.append(torch.randint(0, 100, (n,), dtype=torch.uint8)); at += n
header["final.weight"] = dict(dtype="F32", shape=[3], data_offsets=[at, at + 12]); blobs.append(torch.zeros(12, dtype=torch.uint8))
head = json.dumps(header).encode()
with open(path, "wb") as f:
    f.write(struct.pack("<Q", len(head)) + head + b"".join(b.numpy().tobytes() for b in blobs))
want = dict(zip(header, blobs))


class Event:
    done = False

    def query(self):
        return self.done

    def synchronize(self):
        while not self.done:                                         # called by the thread that reads
            one_job(self)


class Stream:
    def __init__(self, device=None):
        self.jobs = []
        streams.append(self)

    def wait_event(self, e):
        self.jobs.append(("wait", e))

    def record_event(self):
        e = Event()
        self.jobs.append(("record", e))
        return e


streams, now, lock = [], [None], threading.Lock()
main = Stream()


@contextlib.contextmanager
def on(stream):
    now[0] = stream
    yield
    now[0] = None


torch.cuda.Stream, torch.cuda.stream, torch.cuda.current_stream = Stream, on, lambda d=None: main
torch.Tensor.record_stream = lambda self, s: None
copy = torch.Tensor.copy_
torch.Tensor.copy_ = lambda self, src, **k: copy(self, src) if now[0] is None else now[0].jobs.append(("copy", self, src))


def play():
    """Runs what was handed in, the streams in a random order."""
    while any(s.jobs for s in streams):
        one_job()


def one_job(until=None):
    with lock:                                                       # two threads may play
        if until and until.done or not any(s.jobs for s in streams):
            return
        ready = [s for s in streams if s.jobs and not (s.jobs[0][0] == "wait" and not s.jobs[0][1].done)]
        assert ready, "both streams wait for each other"
        job = random.choice(ready).jobs.pop(0)
        if job[0] == "record":
            job[1].done = True
        elif job[0] == "copy":
            copy(job[1], job[2])
        elif job[0] == "check":
            for key, x in job[1]:
                assert torch.equal(x.reshape(-1).view(torch.uint8), want[key]), key


file, device = files.SafeFile(path), torch.device("cpu")
sizes, (keys, rest) = T.layer_sizes(file), T.layer_keys(file)
assert rest == ["final.weight"]
for away in ([*range(40)], [5], [0], [0, 39], [*range(2, 38)], [*range(0, 40, 3)], [1, 2, 3, 38], [7, 8], sorted(random.sample(range(40), 17))):
    t = T.Trunk(file, away, device)
    assert t.size == sum(sizes[i] for i in away)
    stay = file.load(device, keys=rest + [k for i in range(40) if i not in away for k in keys[i]])
    for i in range(40):
        if i not in away:
            assert all(torch.equal(stay.tensor(k).view(torch.uint8), want[k]) for k in keys[i])
    for turn in range(30):
        s, tail = T.Shuttle(t, sizes, device), random.random() < .5
        for step in range(3):
            for i in away:
                v = s.get(i)
                views = [(k, v.tensor(k)) for k in keys[i]]
                assert all(x.dtype == files.TYPES[file.at[k][0]] and x.shape == torch.Size(file.at[k][1]) for k, x in views)
                main.jobs.append(("check", views))
                s.done(i)
                if tail and random.random() < .1:
                    play()
        play()
        streams[1:] = []
    t.close()
    if len(s.room) == 0 or len(away) < 2:
        continue
    for disk in (away, away[:1], sorted(random.sample(away, 2)), sorted(random.sample(away, len(away) // 2 + 1))):
        t = T.Trunk(file, away, device, disk=disk)
        assert t.size == sum(sizes[i] for i in away if i not in disk) + 2 * t.feed.each and t.feed.each >= max(sizes[i] for i in disk) - 256 * 3
        for clip in range(6):
            s = T.Shuttle(t, sizes, device)
            for step in range(3):
                for i in away[:len(away) // 2] if clip == 2 and step == 2 else away:             # one clip is stopped half way
                    v = s.get(i)
                    main.jobs.append(("check", [(k, v.tensor(k)) for k in keys[i]]))
                    s.done(i)
                    if random.random() < .2:
                        play()
            play()
            streams[1:] = []
        t.close()
        print(len(disk), "of", len(away), "layers from the SSD in every step: every layer right in every order")
    print(len(away), "layers in RAM, room on the card", round(len(s.room) / 1e6, 2), "MB: every layer right in every order")
t = T.Trunk(file, [2, 3, 4], device, disk=[2, 3, 4])
read, told, seen = t.feed._read, [], []


def slow(i, place, copied):                                          # how far ahead it reads, and what one failure does
    told.append(i)
    if len(told) == 4:
        raise OSError("once")
    read(i, place, copied)


t.feed._read = slow
s = T.Shuttle(t, sizes, device)
while len(told) < 2:
    time.sleep(.001)
assert told == [2, 3], told                                          # before anybody asks
for step in range(3):
    for i in (2, 3, 4):
        v = s.get(i)
        main.jobs.append(("check", [(k, v.tensor(k)) for k in keys[i]]))
        later = {2: {3, 4}, 3: {4, 2}, 4: {2, 3}}[i]
        assert later <= {slot[0] for slot in t.feed.slots}, (i, t.feed.slots)          # both of the next ones are on their way as soon as this one is used
        s.done(i)
play()
assert len(told) > 8, told                                           # one of them twice
streams[1:] = []
t.close()
t = T.Trunk(file, [2, 3, 4], device, disk=[2, 3, 4])
t.feed.path = path + "x"                                             # the file is gone, or the SSD fails
try:
    T.Shuttle(t, sizes, device).get(2)
    raise SystemExit("no error")
except OSError as e:
    print("a failed reading is told:", e)
t.close()
os.remove(path)
