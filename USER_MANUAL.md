# Operator and administrator manual

Open the portal and sign in with your provisioned account. A full reload ends the portal session; sign in again. Use Analyze to select a supported design profile and upload a legally authorized RGB image. The page validates file type/size before upload, shows a preview, and after analysis displays a next-action banner (based on the result and capture-quality reasons), the full evidence breakdown, a replay check, and this session's analyses. Profile selection is a declared input, not automatic denomination recognition. Multi-channel profiles require the capture API and qualified hardware.

| Result | Action |
|---|---|
| PASS | Experimental evidence satisfies configured checks; follow bank-approved operating policy |
| REVIEW | Refer for supervisor examination |
| SUSPECT | Follow institutional suspect-note procedure; this is not a legal determination |
| RESCAN | Correct capture conditions and acquire again |
| UNSUPPORTED | Use an approved alternative process for the design |
| DEVICE_ERROR | Stop scanning and resolve device availability/calibration |

Decisions shows stored results. Operators see their own records; authorized reviewers can inspect detailed evidence. Supervisors select an eligible REVIEW/SUSPECT decision, choose a disposition and enter a meaningful comment. The review is recorded alongside the original machine result. "Replay decision" recomputes the outcome from the stored evidence and context snapshot and reports whether it reproduces the stored result exactly; it never changes the stored decision.

Administrators create accounts through `/api/v1/users/`, enrol devices, submit versioned profiles and signed model bundles, and inspect the Approvals queue. A second administrator must approve a change. Rejections require a comment. Models are uploaded as separate manifest and artifact files; the signing key must already be pinned. Missing or invalid runtime evidence cannot be used to authenticate.

Use **Users & access → User directory** to add users, filter by role/status, or manage an account. Assign the smallest suitable role. New users normally choose a new password at first sign-in. Manage allows contact/role/status updates, temporary password resets and session revocation. Confirmation dialogs explain the effect before saving. Deactivation preserves the person's decisions and audit history. You cannot deactivate or demote your own administrator account. Use **My account** to change your own password; reset passwords and access changes sign out existing sessions.

**Roles & permissions** shows a table of each role's capabilities. The server enforces these rights on every protected endpoint; the navigation updates from the current account permissions. All data views use tables, including decision reasons/evidence and audit details.

For the current local testing period, the sign-in page includes **Quick sign-in**. Choose a dedicated test role, use Sign in, or reveal its username/password to enter manually. These accounts are for testing access boundaries. Run `python tools/setup_testing_users.py --disable` from the project root when testing ends; this disables the shortcuts and the test accounts.

Inspect Audit for events and use `/api/v1/audit/verify` to check chain continuity. A sync backlog remains local until a receiver acknowledges delivery. If the API is unavailable or a token expires, the portal displays the API error; sign out/sign in after session expiry. Do not repeatedly resubmit a decision without checking whether it was already recorded.
