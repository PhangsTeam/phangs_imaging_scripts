#!/usr/bin/env python
"""Download the ALMA archive data that a set of PHANGS pipeline keys uses.

    python download_from_keys.py --keys <keys directory> [--dest <ms_root>] [--project ID ...]

Reads master_key.txt in the keys directory for the ms_key file name(s) (default
ms_file_key.txt) and ms_root. Takes the project ID and member OUS from the path of every active
(not commented-out) ms_file_key row:

    <project>/science_goal.uid___.../group.uid___.../member.uid___.../calibrated/<ms>

Then downloads, per member, the QA0-pass raw data ('#progenitor' *.asdm.sdm.tar) and the
auxiliary tar (script/, calibration/, qa/). That is all scriptForPI and the PHANGS TP pipeline
need. SemiPass and external data are never downloaded; --products adds the FITS product tars.
The tars unpack into <dest>/<project>/science_goal.*/group.*/member.*/, the layout the key
paths expect (a folder in front of the project in the key path, e.g. Cycle1_650/, is kept).

--dest defaults to ms_root of the master key. If the master key lists several ms_root, the
first one that exists is used, else the first one.

Needs only astroquery (a dependency of phangsPipeline). Examples, run from the scripts/ folder
of phangs_imaging_scripts with the PHANGS-ALMA keys (Leroy et al. 2021):

    # what would be downloaded, member by member
    python download_from_keys.py --keys ../phangs-alma_keys --dest /path/to/uvdata --dry-run
    # only the PHANGS-ALMA large program
    python download_from_keys.py --keys ../phangs-alma_keys --dest /path/to/uvdata \\
        --project 2017.1.00886.L
    # several projects
    python download_from_keys.py --keys ../phangs-alma_keys --dest /path/to/uvdata \\
        --project 2015.1.00956.S 2017.1.00766.S 2018.A.00062.S
    # one galaxy (all its mosaic parts), 7m only
    python download_from_keys.py --keys ../phangs-alma_keys --dest /path/to/uvdata \\
        --target ngc3627 --config 7m

Proprietary data need --username. The password is asked once at the start of a run and kept
in memory for that run only: it is not stored, and the system keyring is not used.

After the download, restore the 12m and 7m calibrated measurement sets with each delivery's
script/*scriptForPI.py in the CASA version of the delivery; TP data need no restore.
"""
import argparse
import collections
import getpass
import glob
import os
import re
import sys
import tarfile

MIRRORS = {
    "eso": "https://almascience.eso.org",
    "nrao": "https://almascience.nrao.edu",
    "nao": "https://almascience.nao.ac.jp",
}
MEMBER_RE = re.compile(r"member\.(uid___A00\d_X[0-9a-f]+_X[0-9a-f]+)")
# project codes like 2017.1.00886.L, 2018.A.00062.S, 2012.1.00650.S; may follow a folder (Cycle1_650/)
PROJECT_RE = re.compile(r"(?:^|/)(\d{4}\.[0-9A-Z]\.\d{5}\.[A-Z])/")


def uid_from_dir(name):
    """uid___A001_X144_X96 -> uid://A001/X144/X96"""
    return "uid://" + name[len("uid___"):].replace("_", "/")


def human(nbytes):
    for unit in ["B", "kB", "MB", "GB", "TB"]:
        if nbytes < 1024 or unit == "TB":
            return "%.1f %s" % (nbytes, unit)
        nbytes /= 1024.0


def list_files(alma, member, with_products):
    """[(url, size, kind)] of the tars to download for one member OUS."""
    files = []
    for row in alma.get_data_info(member, expand_tarfiles=False) or []:
        url = str(row["access_url"])
        sem = str(row["semantics"]).strip()
        if not url.startswith("http") or not url.endswith(".tar"):
            continue
        name = url.rsplit("/", 1)[-1]
        if sem == "#progenitor" and name.endswith(".asdm.sdm.tar"):
            kind = "raw"
        elif sem == "#auxiliary":
            kind = "auxiliary"
        elif sem == "#this" and with_products and "_of_" in name:
            kind = "product"
        else:
            continue  # '#package': SemiPass (non-QA0-pass) or externally contributed data
        size = row["content_length"]
        files.append((url, int(size) if str(size).isdigit() else 0, kind))
    return files


def extract(tar_path, dest):
    """Untar into dest once; a <tar>.extracted marker records success."""
    marker = tar_path + ".extracted"
    if os.path.exists(marker):
        return "already extracted"
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(tar_path) as tf:
        try:
            tf.extractall(dest, filter="data")  # Python >= 3.12: refuses unsafe paths
        except TypeError:
            for m in tf.getmembers():  # older Python: refuse absolute / parent paths
                if m.name.startswith("/") or ".." in m.name.split("/"):
                    raise RuntimeError("unsafe path in %s: %s" % (tar_path, m.name))
            tf.extractall(dest)
    open(marker, "w").close()
    return "extracted"


def read_master_key(keys_dir, name):
    """{key: [values]} of the master key (keys may repeat, e.g. several ms_root or ms_key)."""
    path = os.path.join(keys_dir, name)
    if not os.path.isfile(path):
        sys.exit("no %s in %s" % (name, keys_dir))
    out = collections.defaultdict(list)
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        if line:
            fields = line.split()
            if len(fields) >= 2:
                out[fields[0]].append(fields[1])
    return out


def read_ms_keys(keys_dir, names, include_commented):
    """member uid -> info dict from the ms_file_key rows (active only, unless include_commented)."""
    members = collections.OrderedDict()
    for name in names:
        path = os.path.join(keys_dir, name)
        if not os.path.isfile(path):
            sys.exit("ms_key %s not found in %s" % (name, keys_dir))
        for n, line in enumerate(open(path), start=1):
            stripped = line.strip()
            commented = stripped.startswith("#")
            if commented and not include_commented:
                continue
            fields = stripped.lstrip("#").split()
            if len(fields) < 6:
                continue                     # blank lines, prose comments
            target, _, _, config, _, ms_path = fields[:6]
            m, p = MEMBER_RE.search(ms_path), PROJECT_RE.search(ms_path)
            if not (m and p):
                if not commented:
                    print("  ! %s:%d: no project/member in path %s" % (name, n, ms_path))
                continue
            uid = uid_from_dir(m.group(1))
            info = members.setdefault(uid, {
                "uid": uid, "project": p.group(1), "targets": set(), "configs": set(),
                "prefix": ms_path[:p.start(1)].strip("/"),     # folder in front of the project, if any
                "member_path": ms_path[:m.end()]})
            info["targets"].add(target)
            info["configs"].add(config)
    return members


def member_check(dest, info, n_raw):
    """Problems of an extracted member folder ([] = looks complete)."""
    mdir = os.path.join(dest, info["member_path"])
    if not os.path.isdir(mdir):
        found = glob.glob(os.path.join(dest, info["prefix"], info["project"], "science_goal.*", "group.*",
                                       os.path.basename(info["member_path"])))
        return ["member folder not found" + (" (found %s: other science goal/group than the key)"
                                             % os.path.relpath(found[0], dest) if found else "")]
    problems = []
    asdms = glob.glob(os.path.join(mdir, "raw", "*.asdm.sdm"))
    if n_raw and len(asdms) < n_raw:
        problems.append("raw/ has %d of %d ASDMs" % (len(asdms), n_raw))
    for sub in ("script", "calibration"):
        if not os.path.isdir(os.path.join(mdir, sub)):
            problems.append("no %s/" % sub)
    return problems


def connect(mirror, username=None):
    """astroquery ALMA query object, logged in if a username is given.

    astroquery looks up the password in the system keyring at the login and again for every
    download_files() call, and asks for it when there is no keyring (with warnings). Here the
    password is asked once and kept in memory for this run only; the keyring is never used.
    """
    from astroquery.alma import AlmaClass

    class _Alma(AlmaClass):
        _password = None

        def _get_auth_info(self, username, *, store_password=False, reenter_password=False):
            if self._password is None:
                self._password = getpass.getpass("ALMA archive password for %s: " % username)
            return username, self._password

    alma = _Alma()
    try:
        alma.archive_url = MIRRORS[mirror]
    except Exception:
        pass
    if username:
        try:
            alma.login(username)
        except Exception as exc:
            sys.exit("ALMA login as %s failed: %s" % (username, exc))
        print("Logged in to the ALMA archive as %s." % username)
    return alma


def project_matches(project, wanted):
    """2017.1.00886.L matches '2017.1.00886.L' and '2017.1.00886' (the key's project tag)."""
    project = project.upper()
    return any(project == w or project.rsplit(".", 1)[0] == w for w in wanted)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--keys", required=True, help="keys directory (holds the master key), e.g. ../phangs-alma_keys")
    p.add_argument("--dest", help="ms_root to download into (default: ms_root of the master key)")
    p.add_argument("--master-key", default="master_key.txt", help="master key file name (default: %(default)s)")
    p.add_argument("--project", nargs="+", metavar="ID",
                   help="only these ALMA project IDs, e.g. 2017.1.00886.L 2015.1.00956.S")
    p.add_argument("--target", nargs="+", help="only these targets (as in the key; ngc3627 also matches the mosaic parts ngc3627_1, ...)")
    p.add_argument("--config", nargs="+", help="only these key configs (e.g. 7m 12m tp; '12m' also matches 12m_*)")
    p.add_argument("--member", nargs="+", help="only these member OUS UIDs (uid://A001/...)")
    p.add_argument("--include-commented", action="store_true", help="also members only in commented-out rows")
    p.add_argument("--products", action="store_true", help="also download the FITS product tars")
    p.add_argument("--tar-dir", help="where to keep the downloaded tars (default: <dest>/_tars)")
    p.add_argument("--no-extract", action="store_true", help="download only, do not untar")
    p.add_argument("--delete-tars", action="store_true", help="delete each tar after a successful extraction")
    p.add_argument("--username", help="ALMA archive user, needed for proprietary data (password asked once per run)")
    p.add_argument("--mirror", choices=sorted(MIRRORS), default="eso", help="archive mirror (default: eso)")
    p.add_argument("--dry-run", action="store_true", help="only list what would be downloaded")
    args = p.parse_args()

    keys_dir = os.path.abspath(os.path.expanduser(args.keys))
    master = read_master_key(keys_dir, args.master_key)
    if args.dest:
        dest = args.dest
    elif master.get("ms_root"):
        roots = master["ms_root"]
        dest = next((r for r in roots if os.path.isdir(os.path.expanduser(r))), roots[0])
        if len(roots) > 1:
            print("%d ms_root in %s; using %s (or give --dest)" % (len(roots), args.master_key, dest))
    else:
        sys.exit("no ms_root in %s: give --dest" % os.path.join(keys_dir, args.master_key))
    dest = os.path.abspath(os.path.expanduser(dest))
    ms_keys = master.get("ms_key") or ["ms_file_key.txt"]

    members = read_ms_keys(keys_dir, ms_keys, args.include_commented)
    projects = {x.upper() for x in args.project} if args.project else None
    targets = {t.lower() for t in args.target} if args.target else None
    configs = {c.lower() for c in args.config} if args.config else None
    if projects:
        unknown = sorted(x for x in projects if not any(project_matches(m["project"], {x}) for m in members.values()))
        if unknown:
            print("  ! not in the key(s): %s" % ", ".join(unknown))

    def wanted(info):
        if projects and not project_matches(info["project"], projects):
            return False
        if args.member and info["uid"] not in args.member:
            return False
        if targets and not any(t.lower() in targets or re.sub(r"_\d+$", "", t.lower()) in targets
                               for t in info["targets"]):
            return False
        if configs and not any(c.lower() in configs or c.lower().split("_")[0] in configs
                               for c in info["configs"]):
            return False
        return True

    chosen = [m for m in members.values() if wanted(m)]
    print("Keys: %s (%s)\nDestination (ms_root): %s\n%d member(s) in the key(s), %d selected." % (
        keys_dir, ", ".join(ms_keys), dest, len(members), len(chosen)))
    if not chosen:
        return

    alma = connect(args.mirror, args.username)

    tar_dir = os.path.abspath(args.tar_dir or os.path.join(dest, "_tars"))
    plan, total = [], 0
    for info in chosen:
        files = list_files(alma, info["uid"], args.products)
        todo = []
        for url, size, kind in files:
            tar = os.path.join(tar_dir, url.rsplit("/", 1)[-1])
            if os.path.exists(tar + ".extracted"):
                state = "extracted"
            elif os.path.isfile(tar) and size and os.path.getsize(tar) == size:
                state = "on disk"
            else:
                state = "partial" if os.path.isfile(tar) else "get"
                total += size - (os.path.getsize(tar) if os.path.isfile(tar) else 0)
            todo.append((url, size, kind, tar, state))
        plan.append((info, todo))
        n_raw = sum(1 for f in todo if f[2] == "raw")
        n_get = sum(1 for f in todo if f[4] in ("get", "partial"))
        print("  %-15s %-24s %-22s %-14s %2d raw + %d other tar(s), %9s; %d to download" % (
            info["project"], info["uid"], ",".join(sorted(info["targets"])),
            ",".join(sorted(info["configs"])), n_raw, len(todo) - n_raw,
            human(sum(f[1] for f in todo)), n_get))
        if not todo:
            print("        ! no files listed: proprietary data need --username, or the member is not in the archive")
    print("Total to download: %s" % human(total))
    if args.dry_run:
        return

    os.makedirs(tar_dir, exist_ok=True)
    failed = []
    for info, todo in plan:
        print("\n== %s %s (%s)" % (info["project"], info["uid"], ",".join(sorted(info["targets"]))))
        urls = [f[0] for f in todo if f[4] in ("get", "partial")]
        if urls:
            got = [g for g in (alma.download_files(urls, savedir=tar_dir, cache=False, continuation=True,
                                                   skip_unauthorized=True) or []) if g]
            names = {os.path.basename(g) for g in got}
            missing = [u.rsplit("/", 1)[-1] for u in urls if u.rsplit("/", 1)[-1] not in names]
            if missing:
                failed.append((info, "not downloaded (unauthorized or failed): %s" % ", ".join(missing)))
                print("  ! not downloaded: %s" % ", ".join(missing))
        if args.no_extract:
            continue
        root = os.path.join(dest, info["prefix"])     # the tars hold <project>/science_goal.*/...
        for url, size, kind, tar, state in todo:
            if state == "extracted" or not os.path.isfile(tar):
                continue
            if size and os.path.getsize(tar) != size:
                failed.append((info, "%s incomplete (%s of %s)" % (
                    os.path.basename(tar), human(os.path.getsize(tar)), human(size))))
                print("  ! %s incomplete; run again to resume" % os.path.basename(tar))
                continue
            try:
                status = extract(tar, root)
                print("  %s: %s" % (os.path.basename(tar), status))
                if args.delete_tars and status == "extracted":
                    os.remove(tar)
            except Exception as e:    # keep going with the other tars
                failed.append((info, "extracting %s: %s" % (os.path.basename(tar), e)))
                print("  ! %s: %s" % (os.path.basename(tar), e))
        problems = member_check(dest, info, sum(1 for f in todo if f[2] == "raw"))
        for prob in problems:
            print("  ! %s" % prob)
        if problems:
            failed.append((info, "; ".join(problems)))
        else:
            print("  member complete: %s" % info["member_path"])

    print("\nNext steps:")
    for info, _ in plan:
        tp = all(c.lower() == "tp" for c in info["configs"])
        print("  %-15s %-24s %s" % (info["project"], info["uid"], "TP: no restore needed" if tp
                                    else "restore with script/*scriptForPI.py (CASA version of the delivery)"))
    if failed:
        print("\nProblems (%d):" % len(failed))
        for info, why in failed:
            print("  %-15s %-24s %s" % (info["project"], info["uid"], why))
        sys.exit(1)


if __name__ == "__main__":
    main()
