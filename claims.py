"""主张-证据链生成入口。

用法：
    uv run python claims.py           # 生成 docs/claims.md 并做门控校验
"""

from reslab.claims_runner import build_claims_report


def main() -> None:
    build_claims_report()


if __name__ == "__main__":
    main()
