"""Outline of the PulseFit knowledge base: one entry per article with the facts it must state.

`generate_data.py` asks an LLM to write each article from its facts (and only those facts), then
checks that every number in the facts appears in the article.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from scripts.domain.pulsefit import ESCALATION_SLA, PLANS, POLICY

P = POLICY
B, PL, PR = PLANS
EUR = "EUR"


def money(x: float | str) -> str:
    return f"{float(x):.2f} {EUR}"


@dataclass(frozen=True)
class ArticleSpec:
    category: str
    slug: str
    title: str
    facts: list[str]
    tags: list[str] = field(default_factory=list)


OUTLINE: list[ArticleSpec] = [
    # ---------------------------------------------------------------- account
    ArticleSpec(
        "account",
        "update-personal-details",
        "Updating your personal details",
        [
            "Name, phone number and postal address can be changed in the PulseFit app under Profile > Personal details.",
            "Changing the e-mail address requires confirming a link sent to the new address; the link is valid for 24 hours.",
            "A legal name change (for example after marriage) requires showing an ID document at the front desk of any PulseFit club.",
            "Date of birth cannot be changed in the app; contact support with a copy of an ID document.",
        ],
        ["profile", "email", "name"],
    ),
    ArticleSpec(
        "account",
        "change-home-club",
        "Changing your home club",
        [
            "Members can change their home club once per calendar month in the app under Membership > Home club.",
            "The change takes effect immediately and does not change the monthly price.",
            "Basic and Plus members can visit any PulseFit club, not only their home club; the home club is used for locker rental and member events.",
        ],
        ["home club", "clubs"],
    ),
    ArticleSpec(
        "account",
        "member-card-and-qr",
        "Your member card and QR check-in",
        [
            "Check-in works with the QR code in the PulseFit app or with a physical member card.",
            f"A replacement physical card costs {money(10)} and is issued at the front desk.",
            "The QR code refreshes every 30 seconds; screenshots of the code are not accepted at the turnstile.",
            "If the app is unavailable, staff can check members in with a photo ID.",
        ],
        ["check-in", "qr", "card"],
    ),
    ArticleSpec(
        "account",
        "account-statuses",
        "What your account status means",
        [
            "Active: full access according to your plan.",
            "Paused: the membership is frozen; club access and class bookings are disabled until the freeze ends.",
            f"Blocked: access is suspended, usually after unpaid fees older than {P['failed_payment_grace_days']} days or a breach of the house rules; only the support team can lift a block.",
            "Cancelled: the membership has ended; the app stays available to download invoices for 12 months.",
        ],
        ["status", "blocked", "paused"],
    ),
    ArticleSpec(
        "account",
        "minors-and-age-rules",
        "Age requirements",
        [
            "Members must be at least 16 years old; members aged 16 or 17 need a guardian's signature.",
            f"Guests using a guest pass must be at least {P['guest_pass_min_age']} years old.",
            "Children are not allowed on the training floor, even when accompanied.",
        ],
        ["age", "minors"],
    ),
    ArticleSpec(
        "account",
        "family-and-shared-accounts",
        "Family members and shared accounts",
        [
            "Each membership belongs to one person and cannot be shared or transferred.",
            "Sharing a QR code or card with another person leads to the account being blocked.",
            "Family members can each hold their own membership; there is no family discount at the moment.",
        ],
        ["sharing", "family"],
    ),
    ArticleSpec(
        "account",
        "close-account-after-cancellation",
        "Deleting your account after cancelling",
        [
            "Cancelling a membership does not delete the account automatically.",
            "Account deletion can be requested in the app under Profile > Privacy > Delete account once no payments are outstanding.",
            "Invoices are kept for 10 years because of tax law, even after deletion.",
        ],
        ["delete", "account"],
    ),
    # ---------------------------------------------------------------- login
    ArticleSpec(
        "login",
        "reset-password",
        "Resetting your password",
        [
            "Tap 'Forgot password?' on the login screen and enter the e-mail address of your account.",
            "The reset link is valid for 60 minutes and can be used once.",
            "If no e-mail arrives within 10 minutes, check the spam folder and that the address is the one registered with PulseFit.",
            "Passwords must have at least 10 characters including a number.",
        ],
        ["password", "reset"],
    ),
    ArticleSpec(
        "login",
        "account-locked-after-attempts",
        "Account locked after failed logins",
        [
            f"After {P['max_login_attempts']} failed login attempts the account is locked for {P['lockout_minutes']} minutes.",
            "The lock ends automatically; resetting the password also unlocks the account immediately.",
            "Support cannot see or send your password.",
        ],
        ["locked", "login attempts"],
    ),
    ArticleSpec(
        "login",
        "two-factor-authentication",
        "Two-factor authentication",
        [
            "Two-factor authentication can be turned on under Profile > Security using an authenticator app.",
            "Ten one-time backup codes are shown when two-factor authentication is enabled; store them safely.",
            "If you lose both the phone and the backup codes, support must verify your identity before disabling two-factor authentication; this is handled by the security team.",
        ],
        ["2fa", "security"],
    ),
    ArticleSpec(
        "login",
        "login-with-apple-google",
        "Signing in with Apple or Google",
        [
            "Accounts can be linked to Apple or Google sign-in under Profile > Security > Linked accounts.",
            "Using 'Hide my e-mail' with Apple creates a relay address; support then needs that relay address to find the account.",
            "Unlinking requires a password to be set first.",
        ],
        ["apple", "google", "sso"],
    ),
    ArticleSpec(
        "login",
        "email-not-recognised",
        "The app says my e-mail is not recognised",
        [
            "The account may be registered with a different e-mail address, for example a work address.",
            "Members who joined at a club desk receive an activation e-mail; the account must be activated before the first login.",
            "Activation links expire after 7 days; a new one can be requested on the login screen via 'Activate account'.",
        ],
        ["email", "activation"],
    ),
    ArticleSpec(
        "login",
        "suspicious-login",
        "Suspicious login notification",
        [
            "PulseFit sends an e-mail when the account is used on a new device.",
            "If the login was not you, reset the password immediately and sign out all devices under Profile > Security.",
            "Report unexplained bookings or charges to support so the security team can review them.",
        ],
        ["security", "hacked"],
    ),
    # ---------------------------------------------------------------- billing
    ArticleSpec(
        "billing",
        "billing-cycle",
        "When you are charged",
        [
            "The membership fee is charged monthly in advance on the same day of the month as the start date.",
            "If that day does not exist in a month (for example the 31st), the charge happens on the last day of the month.",
            "Invoices are available in the app under Membership > Invoices as PDF.",
        ],
        ["charge date", "invoice"],
    ),
    ArticleSpec(
        "billing",
        "payment-methods",
        "Accepted payment methods",
        [
            "PulseFit accepts SEPA direct debit, credit and debit cards (Visa, Mastercard) and PayPal.",
            "Cash payments are only possible for shop items at the club desk.",
            "The payment method can be changed in the app under Membership > Payment method; the change applies to the next charge.",
        ],
        ["payment method", "sepa", "card", "paypal"],
    ),
    ArticleSpec(
        "billing",
        "failed-payment",
        "What happens when a payment fails",
        [
            "When a charge fails, PulseFit retries it after 3 days and again after 7 days.",
            f"If the amount is still unpaid after {P['failed_payment_grace_days']} days, the account is blocked until the balance is paid.",
            f"A bank return fee of {money(3.5)} is added for failed SEPA direct debits.",
            "Outstanding balances can be paid by card in the app under Membership > Open payments, which unblocks the account within 15 minutes.",
        ],
        ["failed payment", "debt", "blocked"],
    ),
    ArticleSpec(
        "billing",
        "duplicate-charge",
        "Charged twice for the same month",
        [
            "Duplicate membership charges for the same billing period are refunded automatically once confirmed by the billing system.",
            "A refund to a card or PayPal takes 3 to 5 business days; a SEPA refund takes up to 7 business days.",
            "Members can request a check of a suspected duplicate charge through support.",
        ],
        ["duplicate", "double charge"],
    ),
    ArticleSpec(
        "billing",
        "fees-overview",
        "Overview of fees",
        [
            f"Late class cancellation fee: {money(P['late_cancel_fee'])}.",
            f"No-show fee for a booked class: {money(P['no_show_fee'])}.",
            f"Membership freeze fee: {money(P['freeze_fee_per_month'])} per started month.",
            f"Replacement member card: {money(10)}.",
            f"Failed SEPA direct debit: {money(3.5)}.",
            "There is no joining fee for memberships bought in the app.",
        ],
        ["fees"],
    ),
    ArticleSpec(
        "billing",
        "invoice-company-details",
        "Adding company details to invoices",
        [
            "Company name and VAT ID can be added under Membership > Invoices > Billing details.",
            "Changes apply to future invoices; past invoices can be reissued once per invoice by support.",
            "PulseFit does not split one membership invoice between several payers.",
        ],
        ["invoice", "company", "vat"],
    ),
    ArticleSpec(
        "billing",
        "price-changes",
        "Price changes",
        [
            "PulseFit announces price changes at least 6 weeks in advance by e-mail.",
            "Members may cancel with effect from the date of the price change without notice period if they disagree.",
            "Members on a promotional price keep it until the promotion end date stated in their contract.",
        ],
        ["price increase"],
    ),
    ArticleSpec(
        "billing",
        "vat-and-receipts",
        "VAT and receipts for shop purchases",
        [
            "All prices include 19 % German VAT.",
            "Receipts for shop purchases at the club desk are printed or sent by e-mail on request.",
            "Shop receipts older than 90 days can be re-sent by support.",
        ],
        ["vat", "receipt"],
    ),
    # ---------------------------------------------------------------- refunds
    ArticleSpec(
        "refunds",
        "refund-policy",
        "Refund policy",
        [
            f"Membership fees can be refunded within {P['cooling_off_days']} days of the first charge if the club has not been visited (cooling-off period).",
            "Fees for months in which the member visited a club are not refundable.",
            f"Refund requests must be made within {P['refund_window_days']} days of the charge.",
            f"Refunds up to {money(P['refund_auto_approve_max'])} can be approved directly by support; larger refunds are reviewed by the billing team.",
        ],
        ["refund", "cooling off"],
    ),
    ArticleSpec(
        "refunds",
        "refund-late-cancel-fee",
        "Disputing a late-cancellation or no-show fee",
        [
            "A late-cancellation or no-show fee is waived if the class was cancelled or moved by PulseFit.",
            "A fee is also waived once per calendar year as a goodwill gesture on request.",
            "Medical reasons require a doctor's note and are reviewed by the member services team.",
        ],
        ["fee", "dispute", "no-show"],
    ),
    ArticleSpec(
        "refunds",
        "refund-timeline",
        "How long a refund takes",
        [
            "Approved refunds go back to the original payment method.",
            "Card and PayPal refunds arrive within 3 to 5 business days.",
            "SEPA refunds arrive within 7 business days.",
            "Refunds are not paid in cash or as vouchers unless the member asks for a voucher.",
        ],
        ["refund time"],
    ),
    ArticleSpec(
        "refunds",
        "refund-personal-training",
        "Refunds for personal training sessions",
        [
            "Unused personal training sessions are refundable within 60 days of purchase.",
            f"Personal training sessions cancelled less than {P['pt_cancel_window_hours']} hours before the start are charged in full and are not refundable.",
            "Sessions cancelled by the trainer are refunded automatically or rebooked at the member's choice.",
        ],
        ["personal training", "refund"],
    ),
    ArticleSpec(
        "refunds",
        "refund-after-relocation",
        "Moving away and refunds",
        [
            "Members who move more than 50 km from the nearest PulseFit club can cancel with 30 days' notice instead of waiting for the end of a minimum term.",
            "Proof of the new address (registration certificate) is required.",
            "Fees for months already started are not refunded.",
        ],
        ["moving", "relocation"],
    ),
    ArticleSpec(
        "refunds",
        "refund-status-check",
        "Checking the status of a refund request",
        [
            "Refund requests appear in the app under Membership > Payments with the status pending, approved or rejected.",
            "Pending requests above the support approval limit are reviewed by the billing team within 2 business days.",
            "A rejected request includes the reason; members can reply to the support ticket to contest it.",
        ],
        ["refund status"],
    ),
    ArticleSpec(
        "refunds",
        "chargebacks",
        "Chargebacks through your bank",
        [
            "Please contact support before starting a chargeback; most billing issues are solved faster directly.",
            f"An open chargeback blocks the account until it is resolved, and a fee of {money(15)} may apply if the chargeback is unjustified.",
        ],
        ["chargeback", "bank"],
    ),
    # ---------------------------------------------------------------- plans
    ArticleSpec(
        "plans",
        "plans-overview",
        "PulseFit membership plans",
        [
            f"Basic costs {money(B['monthly_price'])} per month and includes {B['monthly_class_quota']} classes per month.",
            f"Plus costs {money(PL['monthly_price'])} per month and includes {PL['monthly_class_quota']} classes per month and {PL['guest_passes_per_month']} guest pass per month.",
            f"Premium costs {money(PR['monthly_price'])} per month and includes unlimited classes, {PR['guest_passes_per_month']} guest passes per month and access to partner clubs.",
            "All plans include unlimited access to the training floor of every PulseFit club.",
        ],
        ["plans", "prices", "basic", "plus", "premium"],
    ),
    ArticleSpec(
        "plans",
        "upgrade-plan",
        "Upgrading your plan",
        [
            "Upgrades are possible at any time in the app under Membership > Change plan.",
            "An upgrade takes effect immediately; the price difference for the rest of the current month is charged pro rata.",
            "The class quota of the new plan applies immediately, counting classes already used this month.",
        ],
        ["upgrade", "change plan"],
    ),
    ArticleSpec(
        "plans",
        "downgrade-plan",
        "Downgrading your plan",
        [
            "A downgrade takes effect at the start of the next billing period.",
            "Bookings for classes not included in the lower plan (for example Reformer Pilates on Basic) are cancelled at the start of the next period without a fee.",
            "Unused guest passes expire when the plan changes.",
        ],
        ["downgrade", "change plan"],
    ),
    ArticleSpec(
        "plans",
        "class-quota",
        "How the monthly class quota works",
        [
            f"Basic includes {B['monthly_class_quota']} and Plus {PL['monthly_class_quota']} class bookings per billing month; Premium has no limit.",
            "A class counts against the quota when it is booked; cancelling in time returns it to the quota.",
            "Late-cancelled and no-show classes still count against the quota.",
            "Unused classes do not carry over to the next month.",
        ],
        ["quota", "classes"],
    ),
    ArticleSpec(
        "plans",
        "guest-passes",
        "Guest passes",
        [
            f"Plus includes {PL['guest_passes_per_month']} guest pass per month and Premium {PR['guest_passes_per_month']} guest passes per month; Basic has none.",
            "A guest pass is created in the app under Membership > Guest passes and is valid for one day.",
            f"Guests must be at least {P['guest_pass_min_age']} years old and show a photo ID.",
            "The same guest can be invited at most twice per month.",
            "Guest passes do not carry over to the next month.",
        ],
        ["guest pass", "friend"],
    ),
    ArticleSpec(
        "plans",
        "student-and-senior-plans",
        "Student and senior discounts",
        [
            "Students under 27 and seniors over 65 get 20 % off the Basic and Plus plans.",
            "Proof of status must be uploaded in the app and renewed every 12 months.",
            "The discount cannot be combined with other promotions.",
        ],
        ["discount", "student", "senior"],
    ),
    ArticleSpec(
        "plans",
        "corporate-memberships",
        "Corporate memberships",
        [
            "Employers can offer PulseFit through a corporate agreement; the employee pays the price agreed in the contract.",
            "Corporate members manage plan changes through their employer's HR portal, not the PulseFit app.",
            "When employment ends, the corporate membership ends at the end of that month and can be converted to a private membership without a joining fee.",
        ],
        ["corporate", "employer"],
    ),
    ArticleSpec(
        "plans",
        "minimum-term",
        "Minimum term",
        [
            "Memberships bought in the app have no minimum term and can be cancelled monthly.",
            "Promotional memberships may have a minimum term of 6 or 12 months, which is stated in the contract.",
        ],
        ["minimum term", "contract"],
    ),
    # ---------------------------------------------------------------- bookings
    ArticleSpec(
        "bookings",
        "book-a-class",
        "Booking a class",
        [
            "Classes are booked in the app under Classes, by choosing the club, the day and the class.",
            f"Classes can be booked up to {P['booking_horizon_days']} days in advance.",
            f"A member can hold at most {P['max_active_bookings']} upcoming bookings at the same time.",
            "Some classes need a minimum plan: Boxfit and Aqua Power need Plus or Premium, Reformer Pilates needs Premium.",
        ],
        ["book", "classes"],
    ),
    ArticleSpec(
        "bookings",
        "cancel-a-booking",
        "Cancelling a class booking",
        [
            "Bookings are cancelled in the app under My bookings > Cancel.",
            f"Cancellation is free until {P['class_cancel_window_hours']} hours before the class starts and the class goes back to the monthly quota.",
            f"Cancelling later than {P['class_cancel_window_hours']} hours before the start costs a late-cancellation fee of {money(P['late_cancel_fee'])}, and the class still counts against the quota.",
            "Bookings cannot be cancelled after the class has started.",
        ],
        ["cancel", "late cancellation"],
    ),
    ArticleSpec(
        "bookings",
        "no-show-policy",
        "No-show policy",
        [
            f"Not attending a booked class without cancelling costs a no-show fee of {money(P['no_show_fee'])}.",
            "Check-in for a class closes 5 minutes after the start; arriving later counts as a no-show.",
            "Three no-shows within 30 days suspend class booking for 7 days.",
        ],
        ["no-show", "fee"],
    ),
    ArticleSpec(
        "bookings",
        "waitlist",
        "Waitlists for full classes",
        [
            f"When a class is full, members can join the waitlist; up to {P['waitlist_max']} people can wait per class.",
            "A free spot is offered automatically to the first person on the waitlist, who receives a push notification.",
            f"Waitlist spots that become available less than {P['class_cancel_window_hours']} hours before the start must be accepted within 30 minutes.",
            "Being on a waitlist does not count against the class quota until a spot is confirmed.",
        ],
        ["waitlist", "full class"],
    ),
    ArticleSpec(
        "bookings",
        "class-cancelled-by-club",
        "When PulseFit cancels a class",
        [
            "If PulseFit cancels a class, all participants get a push notification and an e-mail.",
            "The class returns to the monthly quota automatically.",
            "Fees for a class cancelled by PulseFit are never charged.",
        ],
        ["class cancelled", "instructor"],
    ),
    ArticleSpec(
        "bookings",
        "reschedule-booking",
        "Moving a booking to another time",
        [
            "Bookings cannot be moved directly; cancel the booking and book the new class.",
            f"Cancelling at least {P['class_cancel_window_hours']} hours before the start is free, so rescheduling early costs nothing.",
        ],
        ["reschedule", "change time"],
    ),
    ArticleSpec(
        "bookings",
        "booking-not-showing",
        "My booking does not appear in the app",
        [
            "Pull down on My bookings to refresh; bookings sync within one minute.",
            "A booking confirmation is also sent by e-mail.",
            "If a booking is missing and no e-mail was received, the booking was not completed, often because the class became full during checkout.",
        ],
        ["booking missing", "sync"],
    ),
    ArticleSpec(
        "bookings",
        "sauna-slots",
        "Booking the sauna",
        [
            "Sauna slots of 90 minutes are available in clubs with a sauna for Plus and Premium members.",
            "Sauna slots do not count against the class quota.",
            f"The same cancellation window of {P['class_cancel_window_hours']} hours applies; late cancellation of a sauna slot is free of charge.",
        ],
        ["sauna", "wellness"],
    ),
    # ---------------------------------------------------------------- classes
    ArticleSpec(
        "classes",
        "class-types",
        "Class types at PulseFit",
        [
            "Yoga Flow (60 min), HIIT 30 (30 min), Spin Express (45 min), Pilates Mat (50 min) and Mobility Lab (40 min) are included in every plan.",
            "Boxfit (45 min) and Aqua Power (45 min) need Plus or Premium.",
            "Reformer Pilates (50 min, 8 places) needs Premium.",
        ],
        ["yoga", "hiit", "spin", "pilates", "boxfit"],
    ),
    ArticleSpec(
        "classes",
        "what-to-bring",
        "What to bring to a class",
        [
            "Bring a towel; towels are required on all mats and machines.",
            "Mats and equipment are provided; members may bring their own yoga mat.",
            "Aqua Power requires swimwear and a swim cap.",
            "Spin shoes with SPD cleats can be used; normal trainers work too.",
        ],
        ["equipment", "towel"],
    ),
    ArticleSpec(
        "classes",
        "beginners",
        "Classes for beginners",
        [
            "Classes marked 'Intro' in the timetable are suitable for beginners.",
            "Every new member can book one free 30-minute onboarding session with a trainer in the first month.",
            "Instructors offer easier variations in all classes; tell the instructor about injuries before the class.",
        ],
        ["beginner", "onboarding"],
    ),
    ArticleSpec(
        "classes",
        "online-classes",
        "On-demand online classes",
        [
            "The PulseFit app includes more than 200 on-demand video classes for all members at no extra cost.",
            "Online classes do not count against the class quota.",
            "Videos can be downloaded for offline use on up to 3 devices.",
        ],
        ["online", "video", "on-demand"],
    ),
    ArticleSpec(
        "classes",
        "instructor-feedback",
        "Giving feedback about a class or instructor",
        [
            "Members can rate a class in the app within 48 hours after it ends.",
            "Detailed feedback or complaints about an instructor are forwarded to the club manager, who replies within 5 business days.",
        ],
        ["feedback", "instructor"],
    ),
    ArticleSpec(
        "classes",
        "class-timetable-changes",
        "Timetable changes",
        [
            "Timetables are published every Monday for the following 14 days.",
            "Permanent timetable changes are announced at least 2 weeks in advance in the app.",
            "Substitute instructors may lead a class without notice; this is not a reason for a fee refund.",
        ],
        ["timetable", "schedule"],
    ),
    # ---------------------------------------------------------------- clubs
    ArticleSpec(
        "clubs",
        "club-locations-hours",
        "Club locations and opening hours",
        [
            "PulseFit Berlin Mitte and Berlin Kreuzberg are open Monday to Sunday 06:00-23:00.",
            "PulseFit Hamburg Altona is open Monday to Friday 06:00-23:00 and Saturday to Sunday 08:00-21:00.",
            "PulseFit Munich Schwabing is open Monday to Sunday 06:00-22:00.",
            "PulseFit Cologne Ehrenfeld is open Monday to Sunday 07:00-22:00.",
            "On public holidays all clubs open 08:00-20:00.",
        ],
        ["opening hours", "locations"],
    ),
    ArticleSpec(
        "clubs",
        "lockers",
        "Lockers and lost property",
        [
            "Day lockers are free and must be emptied before the club closes; lockers left locked overnight are opened by staff.",
            f"Monthly locker rental at the home club costs {money(7.5)} per month.",
            "Lost property is kept at the front desk for 4 weeks and then donated.",
        ],
        ["locker", "lost property"],
    ),
    ArticleSpec(
        "clubs",
        "house-rules",
        "House rules",
        [
            "Wipe down equipment after use and use a towel on all benches and mats.",
            "Filming other members without their consent is not allowed.",
            "Personal training by external trainers is not allowed in PulseFit clubs.",
            "Serious or repeated breaches of the house rules can lead to the account being blocked.",
        ],
        ["rules", "conduct"],
    ),
    ArticleSpec(
        "clubs",
        "parking-and-access",
        "Parking, bikes and accessibility",
        [
            "All PulseFit clubs have bike parking; Munich Schwabing and Cologne Ehrenfeld have car parks with 2 hours free parking for members.",
            "All clubs except Berlin Kreuzberg are fully wheelchair accessible.",
            "Assistance dogs are welcome in all clubs.",
        ],
        ["parking", "accessibility"],
    ),
    ArticleSpec(
        "clubs",
        "showers-and-towels",
        "Showers, towels and amenities",
        [
            "Showers and changing rooms are free for all members.",
            f"Towel rental costs {money(2)} per visit; Premium members get free towels.",
            "Hair dryers and drinking-water fountains are available in all clubs.",
        ],
        ["shower", "towel", "amenities"],
    ),
    ArticleSpec(
        "clubs",
        "crowding-live-occupancy",
        "Checking how busy a club is",
        [
            "The app shows live occupancy of each club under Clubs > Live occupancy.",
            "Peak times are usually weekdays 17:00-20:00.",
        ],
        ["occupancy", "busy"],
    ),
    ArticleSpec(
        "clubs",
        "injury-in-club",
        "Accidents and injuries in a club",
        [
            "Every club has a first-aid kit and a defibrillator at the front desk, and staff trained in first aid.",
            "Accidents must be reported to the staff on site the same day so an incident report can be written.",
            "Claims for damages are handled by the PulseFit legal team; support forwards the case and cannot decide on compensation.",
        ],
        ["injury", "accident", "safety"],
    ),
    # ---------------------------------------------------------------- app / technical
    ArticleSpec(
        "app",
        "app-requirements",
        "Supported devices and app versions",
        [
            "The PulseFit app supports iOS 17 or newer and Android 12 or newer.",
            "Only the two most recent app versions are supported; older versions are blocked at login.",
            "A web version is available at app.pulsefit.example for bookings and invoices.",
        ],
        ["ios", "android", "version"],
    ),
    ArticleSpec(
        "app",
        "app-crashes",
        "The app crashes or freezes",
        [
            "Update the app to the latest version and restart the phone.",
            "If the problem continues, log out, clear the app cache (Android) or reinstall the app (iOS); bookings and data are stored in the account, not on the phone.",
            "Send the app version and phone model to support if the crash happens again after reinstalling.",
        ],
        ["crash", "bug"],
    ),
    ArticleSpec(
        "app",
        "qr-code-not-working",
        "QR code not accepted at the turnstile",
        [
            "Make sure the screen brightness is at maximum and the app is online, because the code refreshes every 30 seconds.",
            "A blocked or paused account produces an invalid QR code.",
            "Staff at the front desk can check you in manually with a photo ID.",
        ],
        ["qr", "turnstile", "check-in"],
    ),
    ArticleSpec(
        "app",
        "push-notifications",
        "Notifications",
        [
            "Push notifications for bookings, waitlists and class changes can be managed under Profile > Notifications.",
            "Notifications about class cancellations by PulseFit are always sent by e-mail even if push notifications are off.",
        ],
        ["notifications", "push"],
    ),
    ArticleSpec(
        "app",
        "wearables",
        "Connecting wearables",
        [
            "The app syncs workouts with Apple Health and Google Health Connect.",
            "Garmin and Polar can be connected under Profile > Connected apps.",
            "Heart-rate data from wearables is only stored on the device and not on PulseFit servers.",
        ],
        ["wearables", "apple health", "garmin"],
    ),
    ArticleSpec(
        "app",
        "language-settings",
        "Changing the app language",
        [
            "The app is available in English and German; it follows the phone's language by default.",
            "The language can be changed under Profile > Language.",
            "Support answers in English and German.",
        ],
        ["language"],
    ),
    ArticleSpec(
        "app",
        "app-offline-maintenance",
        "App maintenance and outages",
        [
            "Planned maintenance takes place on Tuesdays between 02:00 and 04:00 and is announced in the app.",
            "During outages the current status is posted at status.pulsefit.example.",
            "Clubs stay open during app outages and staff check members in manually.",
        ],
        ["outage", "maintenance", "down"],
    ),
    # ---------------------------------------------------------------- privacy
    ArticleSpec(
        "privacy",
        "data-we-store",
        "What data PulseFit stores",
        [
            "PulseFit stores contact details, membership and payment data, bookings and check-in times.",
            "Check-in history is kept for 24 months; payment data for 10 years because of tax law.",
            "Camera recordings in clubs are deleted after 72 hours unless needed for an incident investigation.",
        ],
        ["gdpr", "data"],
    ),
    ArticleSpec(
        "privacy",
        "data-export",
        "Requesting a copy of your data",
        [
            "A copy of your personal data can be requested in the app under Profile > Privacy > Export data.",
            f"The export is provided within {P['data_export_days']} days as a downloadable file.",
            "For security reasons the download link is sent only to the e-mail address of the account.",
        ],
        ["export", "gdpr", "access request"],
    ),
    ArticleSpec(
        "privacy",
        "marketing-consent",
        "Marketing e-mails and consent",
        [
            "Marketing e-mails are only sent with consent, which can be withdrawn under Profile > Privacy > Marketing.",
            "Service e-mails (invoices, booking confirmations, security notices) are always sent.",
            "Unsubscribing takes effect within 48 hours.",
        ],
        ["marketing", "newsletter", "unsubscribe"],
    ),
    ArticleSpec(
        "privacy",
        "data-deletion",
        "Deleting your personal data",
        [
            "Deletion requests are processed within 30 days.",
            "Data that must be kept by law (invoices) is restricted instead of deleted.",
            "An active membership must be cancelled before the account can be deleted.",
        ],
        ["delete", "gdpr", "erasure"],
    ),
    ArticleSpec(
        "privacy",
        "privacy-contact",
        "Contacting the data protection officer",
        [
            "The data protection officer can be reached at privacy@pulsefit.example.",
            "Complaints about data protection are handled by the privacy team and answered within 30 days.",
        ],
        ["dpo", "privacy contact"],
    ),
    # ---------------------------------------------------------------- promotions
    ArticleSpec(
        "promotions",
        "refer-a-friend",
        "Refer a friend",
        [
            "Members get one free month for every friend who joins with their referral code and stays at least 2 months.",
            "The friend gets the first month at 50 % off.",
            "Free months are applied automatically to the next charge; at most 6 free months per year.",
        ],
        ["referral", "friend"],
    ),
    ArticleSpec(
        "promotions",
        "promo-codes",
        "Using a promo code",
        [
            "Promo codes are entered when buying a membership in the app; they cannot be added after purchase.",
            "Only one promo code can be used per membership.",
            "Expired codes cannot be reactivated by support.",
        ],
        ["promo code", "voucher"],
    ),
    ArticleSpec(
        "promotions",
        "gift-cards",
        "Gift cards",
        [
            "Gift cards are sold in values of 25, 50 and 100 EUR and are valid for 3 years.",
            "Gift cards can pay for memberships, personal training and shop items.",
            "Gift cards cannot be exchanged for cash.",
        ],
        ["gift card"],
    ),
    ArticleSpec(
        "promotions",
        "summer-challenge",
        "Seasonal challenges",
        [
            "Seasonal challenges (for example the Summer Challenge) are announced in the app.",
            "Members who complete a challenge receive a badge and enter a prize draw.",
            "Challenge participation is free and does not affect the class quota.",
        ],
        ["challenge", "event"],
    ),
    ArticleSpec(
        "promotions",
        "birthday-perk",
        "Birthday perk",
        [
            "Members get a free guest pass in their birthday month, regardless of plan.",
            "The birthday guest pass appears in the app on the first day of the birthday month.",
        ],
        ["birthday", "perk"],
    ),
    ArticleSpec(
        "promotions",
        "loyalty-rewards",
        "Loyalty rewards",
        [
            "After 12 months of continuous membership, members receive a free personal training session.",
            "After 24 months, members get a 10 % discount on shop items.",
            "Frozen months count towards loyalty; cancelled periods reset it.",
        ],
        ["loyalty", "rewards"],
    ),
    # ---------------------------------------------------------------- partners
    ArticleSpec(
        "partners",
        "partner-clubs",
        "Partner clubs",
        [
            "Premium members can visit the partner clubs AquaVita Spa (Berlin), BoulderHaus (Hamburg) and Iron Ring Boxing (Munich).",
            "Partner visits are limited to 4 per partner per month.",
            "Check-in at partner clubs uses the PulseFit QR code.",
            "Basic and Plus members can visit partner clubs at the partner's day price.",
        ],
        ["partner", "aquavita", "boulderhaus", "iron ring"],
    ),
    ArticleSpec(
        "partners",
        "partner-rules",
        "Rules at partner clubs",
        [
            "Partner clubs apply their own house rules and opening hours.",
            "Bookings at partner clubs (for example spa treatments) are made directly with the partner and are paid to the partner.",
            "PulseFit support cannot refund payments made to partner clubs; contact the partner directly.",
        ],
        ["partner", "rules"],
    ),
    ArticleSpec(
        "partners",
        "partner-checkin-problems",
        "Problems checking in at a partner club",
        [
            "Partner check-in only works for Premium members with an active, unpaused account.",
            "If the monthly partner visit limit of 4 is reached, the partner may charge its day price.",
            "Report repeated check-in problems at a partner to support with the partner name and the time of the visit.",
        ],
        ["partner", "check-in"],
    ),
    ArticleSpec(
        "partners",
        "health-insurance",
        "Health insurance subsidies",
        [
            "Some health insurers subsidise memberships; PulseFit issues a membership certificate for this in the app under Membership > Certificates.",
            "PulseFit does not submit claims to insurers on behalf of members.",
        ],
        ["insurance", "certificate"],
    ),
    ArticleSpec(
        "partners",
        "corporate-partner-portal",
        "Corporate partner portal",
        [
            "HR managers of corporate partners manage employee memberships in the corporate portal.",
            "Questions about corporate invoices are handled by the corporate team, not member support.",
        ],
        ["corporate", "hr"],
    ),
    # ---------------------------------------------------------------- personal training
    ArticleSpec(
        "personal_training",
        "book-personal-training",
        "Booking personal training",
        [
            "Personal training (60 minutes, 1:1) costs 49.00 EUR per session and is open to all plans.",
            "Sessions are booked in the app under Personal training by choosing a trainer and a time.",
            "Packs of 5 sessions cost 220.00 EUR and are valid for 6 months.",
        ],
        ["personal training", "trainer", "price"],
    ),
    ArticleSpec(
        "personal_training",
        "cancel-personal-training",
        "Cancelling personal training",
        [
            f"Personal training can be cancelled free of charge until {P['pt_cancel_window_hours']} hours before the session.",
            "Later cancellations and no-shows are charged in full.",
            "Sessions can be moved to another time with the same trainer free of charge if done at least 24 hours in advance.",
        ],
        ["personal training", "cancel"],
    ),
    ArticleSpec(
        "personal_training",
        "choose-trainer",
        "Choosing a trainer",
        [
            "Trainer profiles in the app list qualifications, languages and specialisations.",
            "Members can switch trainers at any time; remaining sessions in a pack stay valid.",
        ],
        ["trainer"],
    ),
    ArticleSpec(
        "personal_training",
        "nutrition-coaching",
        "Nutrition coaching",
        [
            "Nutrition coaching is offered as 45-minute sessions for 39.00 EUR.",
            "Nutrition coaches do not give medical advice; for medical conditions consult a doctor.",
        ],
        ["nutrition"],
    ),
    ArticleSpec(
        "personal_training",
        "body-analysis",
        "Body composition analysis",
        [
            "A body composition scan is available at the front desk for 9.00 EUR; Premium members get one free scan per quarter.",
            "Results are shown in the app and can be deleted by the member at any time.",
        ],
        ["body scan", "analysis"],
    ),
    # ---------------------------------------------------------------- membership changes (freeze / cancel)
    ArticleSpec(
        "membership",
        "freeze-membership",
        "Freezing your membership",
        [
            f"Members can freeze their membership for a minimum of {P['freeze_min_days']} days.",
            f"The yearly freeze allowance is {B['freeze_days_per_year']} days on Basic, {PL['freeze_days_per_year']} days on Plus and {PR['freeze_days_per_year']} days on Premium.",
            f"A freeze costs {money(P['freeze_fee_per_month'])} per started month instead of the regular fee.",
            "During a freeze the account status is paused: club access and class bookings are disabled, and existing bookings in the freeze period are cancelled without fees.",
            "A freeze can be requested in the app or through support and starts on the chosen date.",
        ],
        ["freeze", "pause", "holiday"],
    ),
    ArticleSpec(
        "membership",
        "end-freeze-early",
        "Ending a freeze early",
        [
            "A freeze can be ended early in the app under Membership > Freeze > End now.",
            "Unused freeze days go back to the yearly allowance.",
            "The regular fee is charged pro rata from the day the freeze ends.",
        ],
        ["freeze", "unfreeze"],
    ),
    ArticleSpec(
        "membership",
        "medical-freeze",
        "Freezing for medical reasons or pregnancy",
        [
            "With a doctor's note, a medical freeze is free of charge and does not use the yearly freeze allowance.",
            "Medical freezes are approved by the member services team; the support agent forwards the request with the note.",
            "Pregnancy freezes can last up to 12 months.",
        ],
        ["medical", "pregnancy", "injury"],
    ),
    ArticleSpec(
        "membership",
        "cancel-membership",
        "Cancelling your membership",
        [
            "Memberships are cancelled in the app under Membership > Cancel membership or through support.",
            f"The cancellation takes effect at the end of the first billing period that ends at least {P['cancel_notice_days']} days after the request.",
            "Until then the membership stays active and can be used normally.",
            "A cancellation can be withdrawn before it takes effect.",
        ],
        ["cancel", "terminate", "quit"],
    ),
    ArticleSpec(
        "membership",
        "cancel-during-cooling-off",
        "Cancelling during the cooling-off period",
        [
            f"New members can cancel within {P['cooling_off_days']} days of joining with a full refund if they have not visited a club.",
            "After the first visit, the regular cancellation rules apply.",
        ],
        ["cooling off", "withdrawal"],
    ),
    ArticleSpec(
        "membership",
        "reactivate-membership",
        "Rejoining after cancelling",
        [
            "Former members can rejoin in the app at any time at the current price.",
            "Members who rejoin within 6 months keep their loyalty months.",
            "Outstanding balances must be paid before rejoining.",
        ],
        ["rejoin", "reactivate"],
    ),
    ArticleSpec(
        "membership",
        "blocked-account-help",
        "My account is blocked",
        [
            "A block after a failed payment is lifted automatically within 15 minutes after the open amount is paid in the app.",
            "Blocks for house-rule breaches or suspected misuse can only be reviewed by the member services team.",
            "Support agents cannot lift a block for misuse; they forward the case.",
        ],
        ["blocked", "suspended"],
    ),
    ArticleSpec(
        "membership",
        "transfer-membership",
        "Transferring a membership",
        [
            "Memberships cannot be transferred to another person.",
            "A member who cannot use the membership any more can freeze it or cancel it under the regular rules.",
        ],
        ["transfer"],
    ),
    # ---------------------------------------------------------------- support / escalation
    ArticleSpec(
        "support",
        "contact-support",
        "How to contact PulseFit support",
        [
            "Support is available in the app chat, by e-mail at help@pulsefit.example and at every club front desk.",
            "The app chat answers most questions immediately; complex cases are handed to a specialist.",
            f"Specialists reply to urgent cases {ESCALATION_SLA['P1']}, to normal cases {ESCALATION_SLA['P2']} and to low-priority cases {ESCALATION_SLA['P3']}.",
        ],
        ["contact", "support", "response time"],
    ),
    ArticleSpec(
        "support",
        "complaints",
        "Making a complaint",
        [
            "Complaints can be made through support; they are reviewed by the member services team.",
            "Every complaint receives a reference number and an answer within 5 business days.",
            "If the member is not satisfied with the answer, the complaint can be escalated to the regional manager.",
        ],
        ["complaint"],
    ),
    ArticleSpec(
        "support",
        "speak-to-human",
        "Talking to a person",
        [
            "Members can ask to talk to a person at any time in the chat; the conversation is then handed to a specialist.",
            "Phone support is not offered; specialists may call back for complex cases.",
        ],
        ["human", "agent", "phone"],
    ),
]
