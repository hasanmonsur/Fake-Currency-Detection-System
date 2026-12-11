# Operator and administrator manual

Open the portal and sign in with your provisioned account. A full reload ends the portal session; sign in again. Use Analyze to select a supported design profile and upload a legally authorized RGB image. Profile selection is a declared input, not automatic denomination recognition. Multi-channel profiles require the capture API and qualified hardware.

| Result | Action |
|---|---|
| PASS | Experimental evidence satisfies configured checks; follow bank-approved operating policy |
| REVIEW | Refer for supervisor examination |
| SUSPECT | Follow institutional suspect-note procedure; this is not a legal determination |
| RESCAN | Correct capture conditions and acquire again |
| UNSUPPORTED | Use an approved alternative process for the design |
| DEVICE_ERROR | Stop scanning and resolve device availability/calibration |

Decisions shows stored results. Operators see their own records; authorized reviewers can inspect detailed evidence. Supervisors select an eligible REVIEW/SUSPECT decision, choose a disposition and enter a meaningful comment. The review is recorded alongside the original machine result.

Administrators create accounts through `/api/v1/users/`, enrol devices, submit versioned profiles and signed model bundles, and inspect the Approvals queue. A second administrator must approve a change. Rejections require a comment. Models are uploaded as separate manifest and artifact files; the signing key must already be pinned. Missing or invalid runtime evidence cannot be used to authenticate.

Inspect Audit for events and use `/api/v1/audit/verify` to check chain continuity. A sync backlog remains local until a receiver acknowledges delivery. If the API is unavailable or a token expires, the portal displays the API error; sign out/sign in after session expiry. Do not repeatedly resubmit a decision without checking whether it was already recorded.
