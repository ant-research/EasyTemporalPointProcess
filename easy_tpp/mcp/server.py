"""Optional FastMCP stdio entry point; the SDK is imported only by build_server."""
import contextlib
import functools
import os
import sys


def _quiet(function):
    @functools.wraps(function)
    def call(*args, **kwargs):
        # EasyTPP's default logger binds stdout at import time. Also handle clients
        # embedding this server after the core library has already been imported.
        with contextlib.redirect_stdout(sys.stderr):
            from easy_tpp.utils import logger
            for handler in logger.handlers:
                if getattr(handler, 'stream', None) is sys.__stdout__:
                    handler.setStream(sys.stderr)
            return function(*args, **kwargs)
    return call


def build_server(groups: str | None = None):
    """Register only the groups explicitly selected (train is excluded by default)."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise ImportError(
            "EasyTPP's MCP server supports mcp 1.x; mcp 2.x is not supported yet. "
            "Run pip install 'easy-tpp[mcp]' to install a compatible version."
        ) from exc
    from easy_tpp.mcp.tools import TOOL_GROUPS
    selected = {group.strip() for group in (groups if groups is not None else
                os.environ.get('EASYTPP_MCP_TOOLS', 'data,runs,predict')).split(',') if group.strip()}
    unknown = selected - TOOL_GROUPS.keys()
    if unknown:
        raise ValueError(f'Unknown EASYTPP_MCP_TOOLS groups: {sorted(unknown)}')
    mcp = FastMCP('EasyTPP')
    def register(function):
        quiet = _quiet(function)

        @mcp.tool()
        @functools.wraps(function)
        def registered(*args, **kwargs):
            return quiet(*args, **kwargs)

    for group, functions in TOOL_GROUPS.items():
        if group in selected:
            for function in functions:
                register(function)
    return mcp


def main():
    with contextlib.redirect_stdout(sys.stderr):
        mcp = build_server()
    mcp.run(transport='stdio')


if __name__ == '__main__':
    main()
