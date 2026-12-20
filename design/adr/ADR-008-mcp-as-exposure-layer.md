# ADR-008: MCP as an exposure layer, agents call services in-process

* Status: accepted (2026-11-27)

## Context

Support tools must be available over MCP for external clients. LangGraph agents need the same
operations. The usual bridge, `langchain-mcp-adapters` 0.3.2, requires `mcp<2`, while the current
FastMCP (4.x) is built on `mcp` 2.x.

## Options

1. Downgrade to `mcp` 1.x and FastMCP 2.x so the adapter works.
2. Agents call tools through an MCP client, with a small custom adapter over `fastmcp.Client`.
3. **Agents call the domain services in-process; the FastMCP server wraps the same services.**

## Decision

Option 3. Both the graph tools and the MCP server are thin wrappers over one service layer
(`support_agent.tools.services`). The graph builds tools per request with the authenticated customer
bound in; the MCP server takes the customer identity from its auth context.

## Consequences

* Current library majors; no dependency held back by one adapter.
* One place enforces business rules and identity binding; no serialisation hop inside the process.
* If agents ever need to consume *remote* MCP servers, a ~60-line adapter (`fastmcp.Client.list_tools`
  → `StructuredTool`) is enough, and an MCP client test already exercises the server.
* Write tools accept a `request_id`; repeating it replays the stored result. Without one, every call is
  a new request and only the business rules stop a duplicate.
* The server has no confirmation step of its own. Destructive tools are marked as such
  (`destructiveHint`), and the MCP client is responsible for asking the user.
