"""The review graph and how to run it.

    parse_diff -> build_queries -> retrieve -> grade_context -> analyze
                                   ^              |                |
                                   +-- rewrite_query <-+           v
                       (insufficient, under cap)          verify -> render

Each edge is one `add_edge` call below (the grading branch is one
`add_conditional_edges`). With retrieval off, `retrieve` adds no chunks and
goes straight to `analyze`, skipping `grade_context` (a second conditional
edge).
"""

from functools import partial
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from changesrequested.agent import nodes
from changesrequested.agent.nodes import ReportFormat, ReviewContext
from changesrequested.agent.state import ReviewState
from changesrequested.agent.trace import traced
from changesrequested.config import Settings
from changesrequested.indexing.build import INDEX_ROOT, index_dir
from changesrequested.indexing.embed import embed
from changesrequested.indexing.store import CHUNKS_FILE, read_store
from changesrequested.models.base import ModelAdapter
from changesrequested.retrieval.factory import make_retriever, retriever_name
from changesrequested.retrieval.vector import EmbedFn

NODES = {
    "parse_diff": nodes.parse_diff,
    "build_queries": nodes.build_queries,
    "retrieve": nodes.retrieve,
    "grade_context": nodes.grade_context,
    "rewrite_query": nodes.rewrite_query,
    "analyze": nodes.analyze,
    "verify": nodes.verify,
    "render": nodes.render,
}


class IndexNotFoundError(Exception):
    """The repo has no index for the chunker; run `chreq index` first."""


def build_graph(ctx: ReviewContext):
    graph = StateGraph(ReviewState)
    for name, node in NODES.items():
        bound = partial(node, ctx=ctx)
        if ctx.tracer is not None:
            bound = traced(name, bound, ctx.tracer)
        graph.add_node(name, bound)
    graph.add_edge(START, "parse_diff")
    graph.add_edge("parse_diff", "build_queries")
    graph.add_edge("build_queries", "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        partial(nodes.after_retrieve, ctx=ctx),
        ["grade_context", "analyze"],
    )
    graph.add_conditional_edges(
        "grade_context",
        partial(nodes.after_grade, ctx=ctx),
        ["analyze", "rewrite_query"],
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("analyze", "verify")
    graph.add_edge("verify", "render")
    graph.add_edge("render", END)
    return graph.compile()


def load_context(
    repo: Path,
    chunker: str,
    settings: Settings,
    adapter: ModelAdapter,
    report_format: ReportFormat = "markdown",
    index_root: Path = INDEX_ROOT,
    embed_fn: EmbedFn = embed,
    retrieval: bool = True,
) -> tuple[ReviewContext, str]:
    """The context for reviewing a diff against repo, and its index id.

    Raises IndexNotFoundError rather than building a missing index. With
    `retrieval` False no index is loaded or needed, the context stays empty
    and the index id is `<repo name>/none`.
    """
    repo_name = repo.resolve().name
    if not retrieval:
        ctx = ReviewContext(
            repo=repo,
            settings=settings,
            index_chunks=[],
            retriever=None,
            adapter=adapter,
            report_format=report_format,
            retrieval=False,
        )
        return ctx, f"{repo_name}/none"
    directory = index_dir(repo_name, chunker, index_root)
    if not (directory / CHUNKS_FILE).is_file():
        raise IndexNotFoundError(
            f"no {chunker} index for '{repo_name}' at {directory}; "
            f"run `chreq index {repo} --chunker {chunker}` first"
        )
    chunks, vectors = read_store(directory)
    retriever = make_retriever(
        retriever_name(settings), chunks, vectors, settings, embed_fn
    )
    ctx = ReviewContext(
        repo=repo,
        settings=settings,
        index_chunks=chunks,
        retriever=retriever,
        adapter=adapter,
        report_format=report_format,
    )
    return ctx, f"{repo_name}/{chunker}"


def run_review(ctx: ReviewContext, diff: str, index_id: str) -> ReviewState:
    """Run the graph once on diff and return the final state."""
    result = build_graph(ctx).invoke(ReviewState(diff=diff, index_id=index_id))
    return ReviewState.model_validate(result)
