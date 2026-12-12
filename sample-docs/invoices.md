# Creating and sending invoices

## Creating an invoice

Go to **Invoices → New invoice**, pick a client, add line items and choose a due date. Line items can have their own tax rate. Invoice numbers are assigned automatically in sequence (for example INV-0042), and you can change the prefix under **Settings → Invoices**.

## Currencies

Each client has a default currency, and every invoice can use a different one. Ledgerly supports 38 currencies. Exchange rates are not converted automatically; the amount you enter is the amount the client sees.

## Recurring invoices

On Pro and Team you can make an invoice repeat weekly, monthly, quarterly or yearly. Open the invoice, choose **Make recurring**, and set a start date and an optional end date. Each new invoice is created as a draft or sent automatically, depending on the option you pick.

## Payment reminders

Pro and Team can send automatic reminders 3 days before the due date, on the due date, and 7 days after it. You can turn each reminder on or off and edit the email text under **Settings → Reminders**.

## Editing or voiding a sent invoice

A sent invoice can still be edited; the client sees the updated version from the same link. If the invoice should no longer be paid, use **Void** instead of deleting it, so your numbering has no gaps. Voided invoices stay in reports, marked as void.

## Online payments

Clients can pay invoices by card through Stripe if you connect a Stripe account under **Settings → Payments**. Stripe's own fees apply; Ledgerly does not add a fee.
