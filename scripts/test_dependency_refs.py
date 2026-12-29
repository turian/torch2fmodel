"""Verify immutable GitHub Actions pins and setup-uv SHA-256 checksum enforcement."""
from email.message import Message
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from urllib.request import HTTPSHandler, build_opener
from urllib.response import addinfourl

import dependencies
from dependencies import inventory, remote_ref, require_setup_uv_checksum


def fake_github(pages):
    """Return urllib's real opener over canned responses, and the headers it sent to each URL."""
    sent = []

    class Canned(HTTPSHandler):
        def https_open(self, request):
            status, headers, body = pages[request.full_url]
            sent.append((request.full_url, dict(request.header_items())))
            message = Message()
            for name, value in headers:
                message[name] = value
            response = addinfourl(io.BytesIO(body), message, request.full_url, status)
            response.msg = "canned"
            return response

    return build_opener(Canned).open, sent


class DependencyRefs(unittest.TestCase):
    def test_redirected_requests_do_not_carry_the_token(self):
        first = "https://api.github.com/repos/org/action/tags?per_page=100"
        for target in ("https://api.github.com/repositories/1/tags", "https://elsewhere.invalid/tags"):
            opener, sent = fake_github({first: (302, [("Location", target)], b""), target: (200, [], b"[]")})
            with self.subTest(target=target), patch.dict(os.environ, {"GH_TOKEN": "placeholder"}), \
                    patch.object(dependencies, "urlopen", opener):
                self.assertEqual(dependencies.github_tags("org/action"), [])
                self.assertEqual([url for url, _ in sent], [first, target])
                self.assertEqual(sent[0][1]["Authorization"], "Bearer placeholder")
                self.assertNotIn("Authorization", sent[1][1])

    def test_tag_pages_are_followed_only_within_the_github_api(self):
        first = "https://api.github.com/repos/org/action/tags?per_page=100"
        second = "https://api.github.com/repositories/1/tags?per_page=100&page=2"

        def page(name, link=None):
            links = [("Link", f'<{link}>; rel="next"')] if link else []
            return 200, links, json.dumps([{"name": name}]).encode()

        opener, sent = fake_github({first: page("v2", second), second: page("v1")})
        with patch.dict(os.environ, {"GH_TOKEN": "placeholder"}), patch.object(dependencies, "urlopen", opener):
            self.assertEqual(dependencies.github_tags("org/action"), [{"name": "v2"}, {"name": "v1"}])
        self.assertEqual([(url, headers["Authorization"]) for url, headers in sent],
                         [(first, "Bearer placeholder"), (second, "Bearer placeholder")])
        for link, message in (("https://elsewhere.invalid/tags", "Unexpected pagination URL"),
                              (first, "Pagination loop")):
            opener, sent = fake_github({first: page("v2", link)})
            with self.subTest(link=link), patch.object(dependencies, "urlopen", opener):
                with self.assertRaisesRegex(SystemExit, message):
                    dependencies.github_tags("org/action")
                self.assertEqual([url for url, _ in sent], [first])

    def test_versioned_and_concatenated_pip_commands_fail(self):
        header = '# /// script\n# dependencies = ["modal==1.7.0"]\n# ///\nimport modal\nPACKAGES = ("tool==1",)\n'

        def check(command):
            dependencies.extract_script_packages(header + command, "launcher.py")

        check("""cmd = "pip3.12 --version; " + "pip-3.12 install " + " ".join(PACKAGES) + "; echo " + state""")
        check("""cmd = ["/usr/bin/pip3.12"] + ["--version"]""")
        check('cmd = "pip " + verb + "; echo install " + extra')
        check('import shlex\ncmd = "pip install " + shlex.join(PACKAGES)')
        check('cmd = f"pip3 install --extra-index-url {shlex.quote(url)} {shlex.join(PACKAGES)}"')
        check('cmd = "pip3 install --require-hashes -r /tmp/octave-fuzz/requirements.lock"')
        for command, message in (
            ('cmd = "pip3.12 install extra==2"', "inline pip-install package"),
            ('cmd = "pip install -r /tmp/other.txt"', "Un-audited requirements file"),
            ('cmd = "pip install --requirement requirements.lock"', "Un-audited requirements file"),
            ('cmd = "/usr/bin/pip-3.12 install extra==2"', "inline pip-install package"),
            ('cmd = ["/usr/bin/pip3.12", "install", extra]', "pip-install argv"),
            ('cmd = ["python", "-m", "pip"] + ["install", extra]', "pip-install argv"),
            ('cmd = [sys.executable, "-m", "pip"] + verb + ["install", extra]', "pip-install argv"),
            ('cmd = "pip " + "install extra==2"', "inline pip-install package"),
            ('cmd = "set -e; " + "pip install " + extra', "inline pip-install package"),
            ('cmd = f"pip install " + extra', "inline pip-install package"),
            ('cmd = "pip install " + " ".join(PACKAGES) + " extra"', "inline pip-install package"),
            ('cmd = "pip install " + " ".join(PACKAGES) + extra', "inline pip-install package"),
            ('cmd = "pip " + verb + " install " + extra', "inline pip-install package"),
            ('cmd = f"pip {options} install {extra}"', "inline pip-install package"),
            ('cmd = "pip --quiet install extra==2"', "inline pip-install package"),
            ('cmd = "pip3.13t install extra==2"', "inline pip-install package"),
            ('cmd = "pip.exe install extra==2"', "inline pip-install package"),
            ('cmd = f"pip{version} install extra"', "inline pip-install package"),
            ('cmd = f"pip3.{minor} install extra"', "inline pip-install package"),
            ('cmd = "pip$V install extra"', "inline pip-install package"),
            ('cmd = "pip $FLAGS install extra"', "inline pip-install package"),
            *((f'{rebound}\ncmd = "pip install " + shlex.join(PACKAGES)', "Rebound shlex") for rebound in (
                "shlex = other", "import other as shlex", "from other import shlex", "shlex.join = other",
                "def shlex(): pass", "def f(shlex): pass", "try: pass\nexcept OSError as shlex: pass",
            )),
            ('cmd = f"pip install{flag} {package}  # install"', "inline pip-install package"),
            ('cmd = "pip install " + other.join(PACKAGES)', "pip-install expression"),
            ('cmd = ["pip3.13t", "install", extra]', "pip-install argv"),
            (r'cmd = ["C:\\Python\\Scripts\\pip.exe", "install", extra]', "pip-install argv"),
        ):
            with self.subTest(command=command), self.assertRaisesRegex(SystemExit, message):
                check(command)

    def test_link_checker_uses_the_exact_commit_in_osv(self):
        repo, sha = "turian/verify2fmodel", "ab" * 20
        rows, queries = dependencies.audit_queries(set(), {(repo, sha)})
        self.assertEqual(rows, [("Git commit", repo, sha)])
        self.assertEqual(queries, [{"commit": sha}])

    def test_remote_launcher_pins(self):
        def pins(path):
            return dependencies.extract_script_packages((dependencies.ROOT / path).read_text(), path)

        modal = ("PyPI", "modal", "1.7.0")
        for tool in ("tools/cuda_audit.py", "tools/multigpu_audit.py"):
            self.assertEqual(pins(tool), {modal, ("PyPI", "torchmetrics", "1.9.0"),
                                          ("PyPI", "uv-build", "0.13.15"), ("PyPI", "packaging", "26.4")})
        self.assertEqual(pins("experiments/octave-fuzz/modal_fuzz.py"),
                         {modal, ("PyPI", "torch", "2.13.0"), ("PyPI", "hypothesis", "6.177.1"),
                          ("PyPI", "numpy", "2.5.5")})
        self.assertEqual(pins("experiments/cuda/modal_isolation.py"), {modal, ("PyPI", "torchmetrics", "1.9.0")})
        for path in ("experiments/cuda/modal_stress.py", "experiments/cuda/modal_wheel.py"):
            self.assertEqual(pins(path), {modal})

    def test_missing_loose_or_duplicated_build_backend_pin_fails(self):
        tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=dependencies.ROOT, text=True).split("\0")
        files = [name for name in tracked if name.startswith((".github/", "tools/")) or name in ("pyproject.toml", "uv.lock")]
        pin, project, launcher = "uv-build==0.13.15", "pyproject.toml", "tools/cuda_audit.py"
        constraints, release = dependencies.BUILD_CONSTRAINTS, dependencies.RELEASE_BUILD
        cases = [
            (project, '"uv_build==0.13.15"', "", "exactly one uv_build pin"),
            (project, '"uv_build==0.13.15"', '"uv_build"', "exact pinned package"),
            (project, '"uv_build==0.13.15"', '"uv_build == 0.13.15"', "exact pinned package"),
            (project, '"uv_build==0.13.15"', '"uv_build>=0.13.15"', "exact pinned package"),
            (project, '"uv_build==0.13.15"', '"uv_build==0.13.15", "uv-build==0.13.15"', "exactly one uv_build pin"),
            (project, "uv_build==0.13.15", "uv_build==0.13.12", constraints),
            (project, 'build-backend = "uv_build"', 'build-backend = "uv_build"\nbackend-path = ["."]', "build-system"),
            (project, 'requires = ["uv_build==0.13.15"]\n', "", "build-system"),
            *((name, f'"{pin}",', f'# "{pin}",\n', f"in {name}") for name in (launcher, "tools/multigpu_audit.py")),
            (constraints, pin, "uv-build==0.13.12", "exactly one uv-build pin"),
            (constraints, pin, "uv-build>=0.13.15", "exact pinned package"),
            (constraints, pin, f"{pin} --hash=sha256:{'0' * 64}\n{pin}", "exactly one uv-build pin"),
            (constraints, "--hash=sha256:", "--hash=md5:", "Expected SHA-256 hashes"),
            ("uv.lock", 'name = "uv-build"\nversion', 'name = "other"\nversion', "uv.lock to record"),
            (launcher, f'    "{pin}",\n', "", f"in {launcher}"),
            (launcher, f'"{pin}"', '"uv-build"', "exact pinned package"),
            (launcher, f'"{pin}"', '"uv-build==0.13.12"', f"in {launcher}"),
            (launcher, f'"{pin}"', f'"{pin}", "{pin}"', f"in {launcher}"),
            (release, "uv lock --check", "uv run --with uv_build==0.13.12 true", "Align uv-build"),
            (release, "uv lock --check", "uv run --with uv-build true", "exact pinned package"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in files:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes((dependencies.ROOT / name).read_bytes())
            dependencies.check_build_backend(root, files)
            for name, old, new, message in cases:
                with self.subTest(file=name, change=new):
                    original = (root / name).read_text()
                    self.assertIn(old, original)
                    (root / name).write_text(original.replace(old, new))
                    with self.assertRaisesRegex(SystemExit, message):
                        dependencies.check_build_backend(root, files)
                    (root / name).write_text(original)
            dependencies.check_build_backend(root, files)

    def test_release_build_without_the_hash_check_fails(self):
        local = "./.github/actions/locked-python"
        setup = "astral-sh/setup-uv@" + "a" * 40
        action = {"runs": {"steps": [{"uses": setup, "with": {"enable-cache": "${{ inputs.cache }}"}}]}}
        off = {"uses": local, "with": {"cache": "false"}}

        def workflow(run, extra=None, before=(off,), **conditions):
            jobs = {dependencies.RELEASE_JOB: {**conditions, "steps": [*before, {"run": run}]}}
            return {"jobs": jobs | (extra or {})}

        sdist, wheel = dependencies.RELEASE_COMMANDS
        good = f"uv lock --check  # comment\n{sdist}\n{wheel}\necho done"
        options = f" --build-constraints {dependencies.BUILD_CONSTRAINTS} --require-hashes"
        plain = good.replace(options, "")
        dependencies.check_release_build(workflow(good), action)
        dependencies.check_release_build(workflow(good.replace(" --no-sources", " \\\n  --no-sources")), action)
        # The word build is an argument here, not a uv command.
        dependencies.check_release_build(workflow(good + "\nuv sync --only-group build"), action)
        dependencies.check_release_build(workflow(good, before=[{"uses": local, "with": {"cache": False}}]), action)
        for case, bad in {
            "options removed": workflow(plain),
            "options in a comment": workflow(plain.replace("--out-dir dist", f"--out-dir dist  #{options}")),
            "commands in a comment": workflow(f"# {sdist}\n# {wheel}\npython -m build"),
            "another build with a global option": workflow(good + "\nuv --no-config build"),
            "build with a separate option value": workflow(good + "\nuv --directory . build"),
            "build with a quoted option value": workflow(good + '\nuv --quiet --project "$PWD/a b" build'),
            "right commands only in an unused job": workflow(
                "python -m build", {"unused": {"if": False, "steps": [{"run": good}]}}),
            "skipped job": workflow(good, **{"if": False}),
            "skipped step": {"jobs": {dependencies.RELEASE_JOB: {"steps": [{"if": False, "run": good}]}}},
            "unhashed build in another job": workflow(good, {"other": {"steps": [{"run": plain}]}}),
        }.items():
            with self.subTest(case), self.assertRaisesRegex(SystemExit, "hash-checked"):
                dependencies.check_release_build(bad, action)
        for case, before in {
            "cache on": [{"uses": local, "with": {"cache": "true"}}],
            "cache input removed": [{"uses": local, "with": {"group": "dev"}}],
            "no inputs": [{"uses": local}],
            "no setup step": [],
            "second setup with its default cache": [off, {"uses": setup, "with": {"version": "0.13.10"}}],
        }.items():
            with self.subTest(case), self.assertRaisesRegex(SystemExit, "cache to stay off"):
                dependencies.check_release_build(workflow(good, before=before), action)
        for ignored in ({"enable-cache": True}, {}):
            broken = {"runs": {"steps": [{"uses": setup, "with": ignored}]}}
            with self.subTest(ignored), self.assertRaisesRegex(SystemExit, "pass its cache input"):
                dependencies.check_release_build(workflow(good), broken)

    def test_untracked_install_requests_fail(self):
        header = '# /// script\n# dependencies = ["modal==1.7.0"]\n# ///\n'
        packages = 'PACKAGES = ("tool_x==1.2.3+cpu",)\n'
        call = "import modal\nimage.pip_install(*PACKAGES)\n"
        valid = header + packages + call
        self.assertIn(("PyPI", "tool-x", "1.2.3"), dependencies.extract_script_packages(valid, "launcher.py"))
        joined = valid + """cmd = f"pip install {' '.join(PACKAGES)}; echo {state}" """
        self.assertIn(("PyPI", "tool-x", "1.2.3"), dependencies.extract_script_packages(joined, "launcher.py"))
        for message, changes in (
            ("Un-audited pip-install argv", (
                valid + 'cmd = [sys.executable, "-m", "pip", "install", "extra==2"]',
                valid + 'cmd = ("/bin/pip3", "--isolated", "install", extra)',
            )),
            ("Un-audited pip_install_from_requirements", (
                valid + 'image.pip_install_from_requirements("requirements.txt")',
            )),
            ("Rebound PACKAGES", (
                valid + 'def worker():\n    PACKAGES = ("extra==2",)\n',
                header + 'def worker():\n    PACKAGES = ("extra==2",)\n    image.pip_install(*PACKAGES)',
                valid + 'PACKAGES += ("extra==2",)',
            )),
            ("Indirect access to PACKAGES", (valid + 'PACKAGES.append("extra==2")',)),
            ("Duplicate PACKAGES", (header + packages + packages + call,)),
            ("Un-audited inline pip-install package", (
                valid + 'cmd = f"pip install {extra}"',
                valid + 'cmd = f"pip3 install -q {extra}; echo done"',
                valid + 'cmd = "pip3 install extra==2"',
            )),
            ("Un-audited pip-install expression", (valid + 'cmd = "pip install " + extra',)),
            ("Un-audited pip_install", (
                valid.replace("*PACKAGES", '"extra==2"'), valid.replace("*PACKAGES", '*PACKAGES, "extra==2"'),
                valid.replace("*PACKAGES", '*PACKAGES, extra_options="extra==2"'),
                valid.replace("*PACKAGES", '*PACKAGES, requirements="untracked"'),
            )),
            ("Un-audited uv_pip_install", (valid.replace("pip_install(*PACKAGES)", 'uv_pip_install("extra==2")'),)),
            ("Un-audited launcher package list EXTRA_PACKAGES", (valid + 'EXTRA_PACKAGES = ["extra==2"]',)),
            ("Un-audited editable pip-install", (
                valid + 'cmd = "python -m pip install -e git+https://example.invalid"',
            )),
            ("Attached or abbreviated option", (
                valid + 'cmd = "pip install -r/tmp/other.txt"', valid + 'cmd = "pip install -qe./other"',
                valid + 'cmd = "pip install --requirement=/tmp/other.txt"',
                valid + 'cmd = "pip install --editable=./other"', valid + 'cmd = "pip install --requirem=other.txt"',
            )),
            ("exact pinned package", (valid.replace("==1.2.3+cpu", ">=1.2"), valid.replace("==1.2.3+cpu", ""))),
            ("non-empty static tuple or list", (
                header + "PACKAGES = get_packages()\n" + call, header + "PACKAGES = ()\n" + call,
            )),
            ("Un-audited pip_install", (header + call,)),
            ("must pin modal", (packages + call,)),
        ):
            for change in changes:
                with self.subTest(change=change), self.assertRaisesRegex(SystemExit, message):
                    dependencies.extract_script_packages(change, "launcher.py")

    def test_only_the_published_package_check_installs_unpinned(self):
        path = "experiments/cuda/pypi_check.py"
        source = (dependencies.ROOT / path).read_text()
        call = 'pip_install(f"torch2fmodel[metrics]=={args.version}", force_build=True)'
        self.assertEqual(source.count(call), 1)
        self.assertEqual(dependencies.extract_script_packages(source, path), {("PyPI", "modal", "1.7.0")})
        for changed, name in (
            (source, "experiments/cuda/another_check.py"),
            (source.replace(call, 'pip_install("torch2fmodel[metrics]", force_build=True)'), path),
            (source.replace(call, call.replace("force_build=True", 'extra_options="extra"')), path),
            (source.replace(call, call.replace("pip_install", "uv_pip_install")), path),
            (source + f"\nimage.{call}\n", path),
            (source + '\nimage.pip_install("extra")\n', path),
        ):
            with self.subTest(name=name, tail=changed[-60:]), self.assertRaisesRegex(SystemExit, "Un-audited"):
                dependencies.extract_script_packages(changed, name)

    def test_workflow_commits_and_marketplace_actions(self):
        sha = "ab" * 20
        workflow = "org/reader/.github/workflows/verify.yml"
        self.assertEqual(remote_ref(workflow + "@" + sha), ("org/reader", True, sha))
        self.assertEqual(remote_ref("actions/checkout@" + sha), ("actions/checkout", False, sha))
        for ref in (workflow + "@main", workflow + "@v1.0.0", workflow + "@" + sha[:12],
                    "org/reader/verify.yml@" + sha, "actions/checkout@v7"):
            with self.subTest(ref=ref), self.assertRaisesRegex(SystemExit, "Expected an exact action"):
                remote_ref(ref)

    def test_setup_uv_checksum_accepts_literal_and_matrix_pins(self):
        digest_a = "0123456789abcdef" * 4
        digest_b = "fedcba9876543210" * 4
        step = {"with": {"version": "0.13.10", "checksum": digest_a}}
        self.assertEqual(require_setup_uv_checksum(step, {}, "ci.yml"), (digest_a,))

        matrix_step = {"with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"}}
        include_job = {
            "strategy": {
                "matrix": {
                    "include": [
                        {"os": "macos-latest", "uv_checksum": digest_a},
                        {"os": "windows-latest", "uv_checksum": digest_b},
                    ]
                }
            }
        }
        self.assertEqual(
            require_setup_uv_checksum(matrix_step, include_job, "platform-smoke.yml"),
            (digest_a, digest_b),
        )

        list_job = {"strategy": {"matrix": {"uv_checksum": [digest_a, digest_b]}}}
        self.assertEqual(
            require_setup_uv_checksum(matrix_step, list_job, "platform-smoke.yml"),
            (digest_a, digest_b),
        )

        # Augmenting an existing matrix combination keeps the top-level checksum.
        augment_job = {
            "strategy": {
                "matrix": {
                    "os": ["ubuntu-24.04"],
                    "uv_checksum": [digest_a],
                    "include": [{"os": "ubuntu-24.04", "extra": "flag"}],
                }
            }
        }
        self.assertEqual(
            require_setup_uv_checksum(matrix_step, augment_job, "ci.yml"),
            (digest_a,),
        )

        # GitHub Actions merges a disjoint include row into every existing matrix
        # combination, preserving the top-level uv_checksum.
        disjoint_augment_job = {
            "strategy": {
                "matrix": {
                    "uv_checksum": [digest_a],
                    "include": [{"os": "macos-latest"}],
                }
            }
        }
        self.assertEqual(
            require_setup_uv_checksum(matrix_step, disjoint_augment_job, "ci.yml"),
            (digest_a,),
        )

        # Top-level axis combinations covered by matrix.include (with or without exclude).
        axis_covered_job = {
            "strategy": {
                "matrix": {
                    "os": ["ubuntu-24.04", "macos-latest"],
                    "include": [
                        {"os": "ubuntu-24.04", "uv_checksum": digest_a},
                        {"os": "macos-latest", "uv_checksum": digest_b},
                    ],
                }
            }
        }
        self.assertEqual(
            require_setup_uv_checksum(matrix_step, axis_covered_job, "matrix.yml"),
            (digest_a, digest_b),
        )

        axis_exclude_covered_job = {
            "strategy": {
                "matrix": {
                    "os": ["ubuntu-24.04", "macos-latest"],
                    "exclude": [{"os": "macos-latest"}],
                    "include": [{"os": "ubuntu-24.04", "uv_checksum": digest_a}],
                }
            }
        }
        self.assertEqual(
            require_setup_uv_checksum(matrix_step, axis_exclude_covered_job, "matrix.yml"),
            (digest_a,),
        )

    def test_setup_uv_checksum_rejects_missing_and_malformed_controls(self):
        valid = "0123456789abcdef" * 4
        bad_cases = [
            ("missing-checksum", "Missing setup-uv checksum", {"with": {"version": "0.13.10"}}, {}),
            ("missing-with", "Missing with mapping", {}, {}),
            ("empty-checksum", "Missing setup-uv checksum", {"with": {"version": "0.13.10", "checksum": ""}}, {}),
            ("whitespace-checksum", "Expected 64-lowercase-hex setup-uv checksum", {"with": {"version": "0.13.10", "checksum": "   "}}, {}),
            ("padded-hex", "Expected 64-lowercase-hex setup-uv checksum", {"with": {"version": "0.13.10", "checksum": f" {valid} "}}, {}),
            ("uppercase-hex", "Expected 64-lowercase-hex setup-uv checksum", {"with": {"version": "0.13.10", "checksum": valid.upper()}}, {}),
            ("short-hex", "Expected 64-lowercase-hex setup-uv checksum", {"with": {"version": "0.13.10", "checksum": valid[:-1]}}, {}),
            ("long-hex", "Expected 64-lowercase-hex setup-uv checksum", {"with": {"version": "0.13.10", "checksum": valid + "0"}}, {}),
            ("non-hex", "Expected 64-lowercase-hex setup-uv checksum", {"with": {"version": "0.13.10", "checksum": "g" * 64}}, {}),
            ("non-matrix-expr", "Expected 64-lowercase-hex setup-uv checksum", {"with": {"version": "0.13.10", "checksum": "${{ vars.UV_CHECKSUM }}"}}, {}),
            ("matrix-missing-strategy", "Expected a strategy matrix", {"with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"}}, {}),
            (
                "matrix-dynamic-expression",
                "Expected a static matrix mapping",
                {"with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"}},
                {"strategy": {"matrix": "${{ fromJSON(vars.MATRIX) }}"}},
            ),
            (
                "matrix-include-missing-entry",
                "value for every matrix row",
                {"with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"}},
                {"strategy": {"matrix": {"include": [{"os": "macos-latest", "uv_checksum": valid}, {"os": "windows-latest"}]}}},
            ),
            (
                "matrix-axis-partial-include-uncovered-job",
                "value for every matrix row",
                {"with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"}},
                {
                    "strategy": {
                        "matrix": {
                            "os": ["ubuntu-24.04", "macos-latest"],
                            "include": [{"os": "ubuntu-24.04", "uv_checksum": valid}],
                        }
                    }
                },
            ),
            (
                "matrix-top-level-plus-new-include-missing-checksum",
                "value for every matrix row",
                {"with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"}},
                {
                    "strategy": {
                        "matrix": {
                            "os": ["ubuntu-24.04"],
                            "uv_checksum": [valid],
                            "include": [{"os": "macos-latest"}],
                        }
                    }
                },
            ),
            (
                "matrix-all-excluded-empty",
                "Empty strategy matrix",
                {"with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"}},
                {
                    "strategy": {
                        "matrix": {
                            "os": ["ubuntu-24.04"],
                            "uv_checksum": [valid],
                            "exclude": [{"os": "ubuntu-24.04"}],
                        }
                    }
                },
            ),
            (
                "matrix-all-excluded-plus-uncovered-include",
                "value for every matrix row",
                {"with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"}},
                {
                    "strategy": {
                        "matrix": {
                            "os": ["ubuntu-24.04"],
                            "uv_checksum": [valid],
                            "exclude": [{"os": "ubuntu-24.04"}],
                            "include": [{"os": "macos-latest"}],
                        }
                    }
                },
            ),
            (
                "matrix-empty-exclude-item",
                "non-empty mappings in matrix.exclude",
                {"with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"}},
                {
                    "strategy": {
                        "matrix": {
                            "os": ["ubuntu-24.04"],
                            "uv_checksum": [valid],
                            "exclude": [{}],
                        }
                    }
                },
            ),
            (
                "matrix-non-list-axis",
                "non-empty list for matrix.os",
                {"with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"}},
                {
                    "strategy": {
                        "matrix": {
                            "os": "ubuntu-24.04",
                            "uv_checksum": [valid],
                        }
                    }
                },
            ),
            (
                "matrix-include-bad-hex",
                "value in matrix.include",
                {"with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"}},
                {"strategy": {"matrix": {"include": [{"os": "macos-latest", "uv_checksum": valid.upper()}]}}},
            ),
            (
                "matrix-include-masked-bad-hex",
                "value in matrix.include",
                {"with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"}},
                {
                    "strategy": {
                        "matrix": {
                            "os": ["ubuntu-24.04"],
                            "include": [
                                {"os": "ubuntu-24.04", "uv_checksum": valid.upper()},
                                {"os": "ubuntu-24.04", "uv_checksum": valid},
                            ],
                        }
                    }
                },
            ),
            (
                "matrix-empty-include",
                "Empty strategy matrix",
                {"with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"}},
                {"strategy": {"matrix": {"include": []}}},
            ),
        ]
        for label, message, step, job in bad_cases:
            with self.subTest(control=label), self.assertRaisesRegex(SystemExit, message):
                require_setup_uv_checksum(step, job, "planted.yml")

    def test_inventory_enforces_setup_uv_checksum_case_insensitively(self):
        sha = "12" * 20
        valid_checksum = "0123456789abcdef" * 4
        dependabot = {
            "version": 2,
            "updates": [
                {
                    "package-ecosystem": "github-actions",
                    "directory": "/",
                    "schedule": {"interval": "weekly"},
                    "cooldown": {"default-days": 14},
                }
            ],
        }
        missing_checksum_workflow = {
            "jobs": {
                "ci": {
                    "steps": [
                        {
                            "uses": f"Astral-Sh/Setup-Uv@{sha}",
                            "with": {"version": "0.13.10"},
                        }
                    ]
                }
            }
        }
        valid_workflow = {
            "jobs": {
                "ci": {
                    "steps": [
                        {
                            "uses": f"Astral-Sh/Setup-Uv@{sha}",
                            "with": {"version": "0.13.10", "checksum": valid_checksum},
                        }
                    ]
                }
            }
        }

        def fake_check_output(cmd, **kwargs):
            if cmd[:2] == ["git", "ls-files"]:
                return b".github/dependabot.yml\0.github/workflows/ci.yml\0launcher.py\0"
            if cmd[:2] == ["uv", "--version"]:
                return "uv 0.13.10\n"
            raise AssertionError(f"Unexpected subprocess command: {cmd}")

        fake_yaml = types.SimpleNamespace(safe_load=lambda raw: json.loads(raw))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".github/workflows").mkdir(parents=True)
            (root / ".github/dependabot.yml").write_text(json.dumps(dependabot))
            (root / "launcher.py").write_text('PIP_PACKAGES = ["GPU-tool==1.2.3+cu130"]')
            workflow_path = root / ".github/workflows/ci.yml"
            workflow_path.write_text(json.dumps(missing_checksum_workflow))

            with patch.dict(sys.modules, {"yaml": fake_yaml}), \
                    patch.object(dependencies.subprocess, "check_output", side_effect=fake_check_output):
                with self.assertRaisesRegex(SystemExit, "Missing setup-uv checksum"):
                    inventory(root)

                workflow_path.write_text(json.dumps(valid_workflow))
                packages, actions = inventory(root)
                self.assertIn(("PyPI", "uv", "0.13.10"), packages)
                self.assertIn(("PyPI", "gpu-tool", "1.2.3"), packages)
                self.assertIn(("astral-sh/setup-uv", sha), actions)

                # Planted mixed-case pin mismatch negative control through inventory().
                other_sha = "34" * 20
                misaligned_workflow = {
                    "jobs": {
                        "ci": {
                            "steps": [
                                {
                                    "uses": f"Astral-Sh/Setup-Uv@{sha}",
                                    "with": {"version": "0.13.10", "checksum": valid_checksum},
                                },
                                {
                                    "uses": f"astral-sh/setup-uv@{other_sha}",
                                    "with": {"version": "0.13.10", "checksum": valid_checksum},
                                },
                            ]
                        }
                    }
                }
                workflow_path.write_text(json.dumps(misaligned_workflow))
                with self.assertRaisesRegex(SystemExit, "Align action pins across workflows"):
                    inventory(root)

                for version in ({}, {"version": 0.13}):
                    step = {"uses": f"astral-sh/setup-uv@{sha}", "with": {"checksum": valid_checksum, **version}}
                    workflow_path.write_text(json.dumps({"jobs": {"ci": {"steps": [step]}}}))
                    with self.subTest(version=version), self.assertRaisesRegex(SystemExit, "Missing setup-uv version"):
                        inventory(root)


if __name__ == "__main__":
    unittest.main()
