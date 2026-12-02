import pathlib,json,hashlib,os,sys,time
def fence(root):
    P = pathlib.Path
    root = P(root).resolve()

    def path(p, fd=-1):
        q = P(os.fsdecode(p))
        if not q.is_absolute():
            q = (P.cwd() if fd in (None, -1, -100) else P(os.readlink('/proc/self/fd/' + str(fd)))) / q
        # The Linux null sink stores no bytes and is needed by standard-library
        # subprocess calls during dependency imports. Keep all disk writes fenced.
        if str(q) == '/dev/null':
            import stat
            st = q.lstat()
            if stat.S_ISCHR(st.st_mode) and os.major(st.st_rdev) == 1 and os.minor(st.st_rdev) == 3:
                return
        q.resolve().relative_to(root)

    def audit(e, a):
        if e == 'socket.connect':
            raise PermissionError('native network denied')
        if e == 'open':
            p, m, f = a
            if (isinstance(m, str) and any((c in m for c in 'wax+')) or (isinstance(f, int) and f & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))) and (not isinstance(p, int)):
                path(p)
        if e in ('os.remove', 'os.rmdir'):
            path(a[0], a[1])
        elif e == 'os.mkdir':
            if not P(a[0]).is_dir():
                path(a[0], a[2])
        elif e == 'os.rename':
            path(a[0], a[2])
            path(a[1], a[3])
        elif e in ('os.link', 'os.symlink'):
            raise PermissionError('no new links')
    sys.addaudithook(audit)
