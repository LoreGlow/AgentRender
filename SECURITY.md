# Security and local trust

AgentRender controls editors running with your account's access to files and projects. Treat the daemon, HTTP bridge, MCP client and any process with access to frame buffers as trusted local components. Keep listeners on loopback. Do not expose them to untrusted clients.

Review build manifests, engine checkouts, plugins, patches and environment overrides before use. Local build tools execute code from these sources. Only provide `--build-config` to agents allowed to perform builds. CUDA probing loads the selected native library. Use a separate account and disposable project copies for evaluation. Restrict self-hosted GPU jobs to reviewed revisions.

## Reporting a problem

Use a private GitHub vulnerability report if available, or a private channel listed by a repository maintainer. If neither is available, open a public issue requesting a private contact without disclosing the vulnerability. Include the affected revision, platform, possible impact and a minimal reproduction in the private report. Omit credentials, private scenes, engine code and personal paths.

The current development line is the first target for fixes. There is no guaranteed backport schedule.
