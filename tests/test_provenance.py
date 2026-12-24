"""溯源链测试：Git commit / DVC 数据版本能被正确采集并写入实验记录。"""

from pathlib import Path

import pytest

from reslab.paths import ROOT
from reslab.provenance import collect, dvc_data_version, git_commit, git_dirty


def test_git_commit_is_detected():
    commit = git_commit()
    assert commit is not None
    assert len(commit) >= 7


def test_dvc_pointer_hash_is_parsed():
    pointer = ROOT / "data" / "processed.dvc"
    if not pointer.exists():
        pytest.skip("DVC 指针文件不存在")
    version = dvc_data_version(pointer)
    assert version is not None
    assert version.startswith("md5") is False
    assert "." in version  # 目录型 hash 以 .dir 结尾


def test_dvc_version_of_missing_file_is_none(tmp_path):
    assert dvc_data_version(tmp_path / "nope.dvc") is None


def test_dvc_version_ignores_non_hash_lines(tmp_path):
    pointer = tmp_path / "x.dvc"
    pointer.write_text("outs:\n- path: data\n  size: 1\n", encoding="utf-8")
    assert dvc_data_version(pointer) is None


def test_collect_returns_provenance_keys():
    prov = collect("breast_cancer")
    assert "prov_git_commit" in prov
    assert any(k.startswith("prov_dvc_") for k in prov)
    assert all(not v is None for v in prov.values())


def test_git_dirty_returns_bool():
    assert isinstance(git_dirty(), bool)
