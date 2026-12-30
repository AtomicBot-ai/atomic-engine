import ctypes as c

nv = c.CDLL("nvml.dll")


class Field(c.Structure):
    _fields_ = [
        ("field", c.c_uint),
        ("scope", c.c_uint),
        ("ts", c.c_longlong),
        ("lat", c.c_longlong),
        ("type", c.c_int),
        ("rc", c.c_int),
        ("value", c.c_ulonglong),
    ]


dev = c.c_void_p()


def check(rc):
    if rc:
        raise RuntimeError(f"NVML error {rc}")


check(nv.nvmlInit_v2())
check(nv.nvmlDeviceGetHandleByIndex_v2(0, c.byref(dev)))


def count():
    fields = (Field * 2)(Field(198), Field(197))
    check(nv.nvmlDeviceGetFieldValues(dev, 2, fields))
    return [(v.rc, v.type, v.ts, v.value) for v in fields]


def speed():
    a, b = c.c_uint(), c.c_uint()
    check(nv.nvmlDeviceGetPcieThroughput(dev, 1, c.byref(a)))
    check(nv.nvmlDeviceGetPcieThroughput(dev, 0, c.byref(b)))
    return a.value, b.value


if __name__ == "__main__":
    import time

    for _ in range(3):
        print(count(), speed())
        time.sleep(0.12)
