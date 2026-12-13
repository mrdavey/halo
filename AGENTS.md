# Project instructions

## Halo Search reports

The public GitHub Pages branch serves the overview at the root, the two standalone studies in qwen/ and muse/, and a score replay in verify/. Plain HTML, CSS and JavaScript ship directly. Keep .nojekyll and directory-relative links for the /halo/ project URL. Use python3 -m http.server from the root for a local preview.

Run python3 verify/replay.py and python3 -m unittest discover -s verify before publication. Check both reports and the appendix on mobile and desktop. Preserve the original forecast and the distinct clock used for scheduling. Keep trained weights, bulk datasets, credentials, private trajectories and competition manifests out of this site.

## Engineering and documentation

Include meaningful regression tests with every feature and run the affected checks. Maintain CI for relevant tests, linting, type checks, and builds using verified project commands; prefer existing CI, or GitHub Actions for new GitHub projects.
Keep documentation and this AGENTS.md current with implementation. Periodically compare documentation with code at major milestones and before releases. Maintain a README for setup, running, testing, and deployment as applicable, a safe .env.example when environment configuration is required, and architecture decision documentation when complexity warrants it. Reuse existing equivalents and avoid empty scaffolding.
For interfaces, extend existing design systems and shared components before adding competing patterns or dependencies. Verify main flows in a real browser at desktop and mobile sizes, including keyboard navigation and relevant loading, empty, error, and success states. Fix observed issues and report verification blockers.

## Completion and commits

Use Git for project version control and GitHub as the default remote host. During local project setup, initialize Git at the active project root if it is outside an existing repository. Respect repository and worktree boundaries, avoid nested repositories, and keep secrets and generated artifacts out of version control.

Complete the requested behavior through integration and relevant validation. Fix failures caused by the change and rerun affected checks; repeat passing checks only when new changes or unresolved concerns justify it. Report concrete blockers and continue independent work where possible.
After every completed feature integration, create a local Git commit unless the user explicitly asks to defer it. Review the diff and stage only the intended completed code, tests, and documentation. Preserve unrelated, pre-staged, incomplete, or concurrently edited work. Use the git-commit-complete-changes skill when available.
Use a relevant imperative subject and a body explaining what changed, why, validation results, and material limitations. Report the commit hash and subject, or the concrete blocker. This rule does not authorize pushing or deployment.
