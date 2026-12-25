//! The mail reader's checks, on messages written here: every name, address, payee and amount is
//! invented, and every domain is a reserved one (`.example`, `.invalid`).

use std::{
    fs,
    path::{Path, PathBuf},
};

use base64::engine::general_purpose::STANDARD;
use tempfile::TempDir;

use super::*;

/// The file `name` in `dir`, holding `bytes`.
fn write(dir: &TempDir, name: &str, bytes: impl AsRef<[u8]>) -> PathBuf {
    let path = dir.path().join(name);
    fs::write(&path, bytes).unwrap();
    path
}

/// `text` with `\r\n` line breaks, as mail is sent.
fn crlf(text: &str) -> String {
    text.replace('\n', "\r\n")
}

/// Every item of the file at `path`, no message left out.
fn all(path: &Path) -> Vec<Result<Mail, MailError>> {
    messages(path, None).unwrap().collect()
}

/// The one message of the file at `path`.
fn one(path: &Path) -> Mail {
    let mut items = all(path);
    assert_eq!(items.len(), 1, "{items:?}");
    items.pop().unwrap().unwrap()
}

/// `mail`'s `Message-ID`.
fn id(mail: &Mail) -> &str {
    match &mail.origin {
        Origin::Mail { message_id, .. } => message_id,
        other => panic!("not mail: {other:?}"),
    }
}

/// `mail`'s body: its text after the header lines.
fn body(mail: &Mail) -> &str {
    match mail.text.strip_prefix('\n') {
        Some(body) => body,
        None => mail.text.split_once("\n\n").map_or("", |(_, body)| body),
    }
}

/// `text` in base64, in lines of 76 characters as mail writes it.
fn base64_lines(text: &[u8]) -> String {
    let encoded = STANDARD.encode(text);
    let lines: Vec<&str> = (encoded.as_bytes().chunks(76))
        .map(|c| std::str::from_utf8(c).unwrap())
        .collect();
    lines.join("\n") + "\n"
}

#[test]
fn plain_message() {
    let dir = TempDir::new().unwrap();
    let path = write(
        &dir,
        "bill.eml",
        crlf(
            "From: Juniper Power & Light <billing@juniper-power.example>\n\
             To: Robin Example <robin@example.invalid>\n\
             Subject: Your October bill\n \tis ready\n\
             Date: Tue, 03 Nov 2026 09:30:00 +0000\n\
             Message-ID: <bill-1003@juniper-power.example>\n\
             Content-Type: text/plain; charset=utf-8\n\
             \n\
             Hello Robin,\n\
             \n\
             Amount due: $84.12\n\
             Due by: November 24, 2026\n",
        ),
    );
    let mail = one(&path);
    assert_eq!(
        mail.text,
        "From: Juniper Power & Light <billing@juniper-power.example>\n\
         To: Robin Example <robin@example.invalid>\n\
         Date: Tue, 03 Nov 2026 09:30:00 +0000\n\
         Subject: Your October bill is ready\n\
         \n\
         Hello Robin,\n\
         \n\
         Amount due: $84.12\n\
         Due by: November 24, 2026\n"
    );
    assert_eq!(
        mail.origin,
        Origin::Mail {
            file: path,
            message_id: "<bill-1003@juniper-power.example>".into(),
        }
    );
    assert_eq!(mail.attachments, 0);
}

#[test]
fn quoted_printable_joins_a_soft_break_inside_an_amount() {
    let dir = TempDir::new().unwrap();
    let path = write(
        &dir,
        "qp.eml",
        crlf(
            "Message-ID: <qp@example.invalid>\n\
             Subject: Payment due\n\
             Content-Type: text/plain; charset=UTF-8\n\
             Content-Transfer-Encoding: quoted-printable\n\
             \n\
             Total due: $1,2=\n\
             34.56 by Dec 1  \n\
             Card =E2=80=A2=E2=80=A2 4242=20\n\
             Caf=c3=a9 fee: =E2=82=AC3=2C50\n\
             A lone = stays, as does =ZZ\n",
        ),
    );
    assert_eq!(
        body(&one(&path)),
        "Total due: $1,234.56 by Dec 1\n\
         Card \u{2022}\u{2022} 4242 \n\
         Caf\u{e9} fee: \u{20ac}3,50\n\
         A lone = stays, as does =ZZ\n"
    );
}

#[test]
fn base64_bodies_decode_in_their_charset() {
    let dir = TempDir::new().unwrap();
    let utf8 = "Statement balance: $2,310.07\r\nMinimum payment: $35.00\r\nThank you for \
                banking with Willowmere Credit Union \u{2014} we appreciate your business.\r\n";
    let path = write(
        &dir,
        "utf8.eml",
        format!(
            "Message-ID: <b64@example.invalid>\n\
             Content-Type: text/plain; charset=\"utf-8\"\n\
             Content-Transfer-Encoding: base64\n\
             \n\
             {}",
            base64_lines(utf8.as_bytes())
        ),
    );
    assert_eq!(
        body(&one(&path)),
        "Statement balance: $2,310.07\nMinimum payment: $35.00\nThank you for banking with \
         Willowmere Credit Union \u{2014} we appreciate your business.\n"
    );

    let path = write(
        &dir,
        "latin1.eml",
        format!(
            "Message-ID: <latin1@example.invalid>\n\
             Content-Type: text/plain; charset=ISO-8859-1\n\
             Content-Transfer-Encoding: BASE64\n\
             \n\
             {}",
            base64_lines(b"Caf\xe9 Ondine: \xa312.00\n")
        ),
    );
    assert_eq!(body(&one(&path)), "Caf\u{e9} Ondine: \u{a3}12.00\n");
}

#[test]
fn multipart_takes_the_text_part_and_counts_attachments() {
    let dir = TempDir::new().unwrap();
    let path = write(
        &dir,
        "order.eml",
        crlf(
            "Message-ID: <order@example.invalid>\n\
             Subject: Your order\n\
             MIME-Version: 1.0\n\
             Content-Type: multipart/mixed; boundary=\"outer\"\n\
             \n\
             This is a multi-part message in MIME format.\n\
             --outer\n\
             Content-Type: multipart/alternative; boundary=inner\n\
             \n\
             --inner\n\
             Content-Type: text/plain; charset=utf-8\n\
             \n\
             Order total: $64.20\n\
             --inner\n\
             Content-Type: text/html; charset=utf-8\n\
             \n\
             <html><body><p>Order total: <b>$64.20</b></p></body></html>\n\
             --inner--\n\
             --outer\n\
             Content-Type: application/pdf; name=\"receipt.pdf\"\n\
             Content-Disposition: attachment; filename=\"receipt.pdf\"\n\
             Content-Transfer-Encoding: base64\n\
             \n\
             JVBERi0xLjQK\n\
             --outer\n\
             Content-Type: text/plain\n\
             Content-Disposition: attachment; filename=\"notes.txt\"\n\
             \n\
             Not read: $999.99\n\
             --outer--\n\
             The epilogue is not read: $888.88\n",
        ),
    );
    let mail = one(&path);
    assert_eq!(body(&mail), "Order total: $64.20\n");
    assert_eq!(mail.attachments, 2);
}

#[test]
fn html_alone_is_stripped_to_its_text() {
    let dir = TempDir::new().unwrap();
    let path = write(
        &dir,
        "receipt.eml",
        crlf(
            "Message-ID: <html@example.invalid>\n\
             Content-Type: multipart/alternative; boundary=\"b1\"\n\
             \n\
             --b1\n\
             Content-Type: multipart/related; boundary=\"b2\"\n\
             \n\
             --b2\n\
             Content-Type: text/html; charset=\"utf-8\"\n\
             Content-Transfer-Encoding: quoted-printable\n\
             \n\
             <!DOCTYPE html><html><head><title>Receipt</title><style>p { color: red; }</style>=\n\
             </head><body>\n\
             <!-- a comment: $777.77 --><script>var total =3D \"$999.99\";</script>\n\
             <p>Thanks for your order&nbsp;&amp; welcome!</p>\n\
             <table><tr><td>Plan</td><td>Pro</td></tr><tr><td class=3D\"a>b\">Total</td><td>$1=\n\
             2.00</td></tr></table>\n\
             <p>a &lt; b, 3 <4</p>\n\
             </body></html>\n\
             --b2\n\
             Content-Type: image/png\n\
             Content-ID: <logo>\n\
             Content-Disposition: inline; filename=\"logo.png\"\n\
             Content-Transfer-Encoding: base64\n\
             \n\
             iVBORw0KGgo=\n\
             --b2--\n\
             --b1--\n",
        ),
    );
    let mail = one(&path);
    assert_eq!(
        body(&mail),
        "Thanks for your order & welcome!\nPlan Pro\nTotal $12.00\na < b, 3 <4\n"
    );
    // The logo is part of the HTML, not an attachment.
    assert_eq!(mail.attachments, 0);
}

#[test]
fn html_text_keeps_what_a_reader_sees() {
    // A quote opens a value only after `=`; a `>` inside one ends no tag.
    assert_eq!(
        html_text("<td width=100 don't>Total $5</td><a title=\"x>y\">Pay</a>"),
        "Total $5 Pay"
    );
    // An element with no end tag hides nothing after it, however often it comes.
    assert_eq!(html_text(&"<script>x".repeat(3)), "xxx");
    assert_eq!(
        html_text("<style>p {}</style>Due &#36;9.99&#x21; &bogus;"),
        "Due $9.99! &bogus;"
    );
}

#[test]
fn raised_cents_are_cents() {
    for (html, text) in [
        ("<span>$49</span><sup>99</sup>", "$49.99"),
        ("$49 <sup><b>99</b></sup>/mo", "$49.99/mo"),
        ("<sup>$</sup>1,299<sup>99</sup>", "$1,299.99"),
        ("1.299<sup>99</sup> EUR", "1.299,99 EUR"),
        ("49,<sup>99</sup> €", "49,99 €"),
        // A note's number, a power and a day are none.
        ("$49.99<sup>12</sup>", "$49.99 12"),
        ("$49<sup>1</sup>", "$49 1"),
        ("5 m<sup>2</sup>", "5 m2"),
        ("Oct 5, 2026<sup>12</sup> total", "Oct 5, 2026 12 total"),
        // Numbers that a page's styles set apart stay apart; one it only lets break does not.
        ("<b>$49</b><i>99</i>", "$49 99"),
        ("<td>2</td><td>$5</td>", "2 $5"),
        ("Ref 4<wbr>471<!-- -->2", "Ref 44712"),
    ] {
        assert_eq!(html_text(html), text, "{html}");
    }
}

#[test]
fn a_plain_part_that_shows_nothing_does_not_hide_the_html() {
    let dir = TempDir::new().unwrap();
    let read = |plain: &str, html: &str| {
        let message = format!(
            "From: r@grocer.invalid\nMessage-ID: <a@b.invalid>\nSubject: Receipt\n\
             Content-Type: multipart/alternative; boundary=b\n\n\
             --b\nContent-Type: text/plain\n\n{plain}\n\
             --b\nContent-Type: text/html\n\n{html}\n--b--\n"
        );
        body(&one(&write(&dir, "m.eml", message))).trim().to_owned()
    };
    let html = "<p>Order total: $64.20</p>";
    for plain in [
        "",
        " \n\n",
        "Please view this email in an HTML capable client, at https://grocer.invalid/m/4471.",
    ] {
        assert_eq!(read(plain, html), "Order total: $64.20", "{plain:?}");
    }
    // The plain part that shows a sum, or beside an HTML part that shows none, is the one read.
    assert_eq!(read("Total: $64.20", html), "Total: $64.20");
    assert_eq!(
        read("Your parcel is here.", "<p>Your parcel</p>"),
        "Your parcel is here."
    );
}

#[test]
fn a_header_does_not_close_the_head() {
    assert_eq!(
        html_text(
            "<html><head><meta charset=utf-8><body><p>Total: $45.00</p><header>Shop</header>"
        ),
        "Total: $45.00\nShop"
    );
}

#[test]
fn a_mailbox_exported_as_a_folder_is_read() {
    let dir = TempDir::new().unwrap();
    let package = dir.path().join("Receipts.mbox");
    std::fs::create_dir(&package).unwrap();
    // The folder alone is no mailbox.
    assert!(matches!(messages(&package, None), Err(MailError::NotMail)));
    std::fs::write(
        package.join("mbox"),
        "From r@grocer.invalid Tue Nov  3 09:15:00 2026\nFrom: r@grocer.invalid\n\
         Message-ID: <a@grocer.invalid>\n\nOrder total: $45.00\n\n",
    )
    .unwrap();
    for path in [package.join("mbox"), package] {
        let mail = one(&path);
        assert_eq!(body(&mail).trim(), "Order total: $45.00");
        // Each message is of the file the user added.
        assert!(matches!(&mail.origin, Origin::Mail { file, .. } if *file == path));
    }
}

#[test]
fn encoded_header_words_decode() {
    let dir = TempDir::new().unwrap();
    let path = write(
        &dir,
        "words.eml",
        format!(
            "Message-ID: <words@example.invalid>\n\
             From: =?ISO-8859-1?Q?Jos=E9_Example?= <jose@example.invalid>\n\
             Subject: =?UTF-8?B?{}?= =?utf-8?q?Caf=C3?=\n  =?UTF-8?Q?=A9_Ondine?= =?bogus?x?y?= ok\n\
             \n\
             Paid: $12.00\n",
            STANDARD.encode("Your receipt from ")
        ),
    );
    assert_eq!(
        one(&path).text,
        "From: Jos\u{e9} Example <jose@example.invalid>\n\
         Subject: Your receipt from Caf\u{e9} Ondine =?bogus?x?y?= ok\n\
         \n\
         Paid: $12.00\n"
    );

    // A decoded line break cannot start a line of its own in the text.
    let path = write(
        &dir,
        "inject.eml",
        "Message-ID: <inject@example.invalid>\n\
         Subject: =?UTF-8?Q?Hello=0ADate:_Thu,_1_Jan_2026?=\n\
         \n\
         Hi\n",
    );
    assert_eq!(
        one(&path).text,
        "Subject: Hello Date: Thu, 1 Jan 2026\n\nHi\n"
    );
}

/// Three messages, as Takeout writes them, the second with body lines that start with "From ":
/// one quoted by the writer, two not.
const THREE: &str = "From 1790000000000000001@xxx Thu Oct 01 10:00:00 +0000 2026\n\
X-Gmail-Labels: Inbox\n\
Message-ID: <m1@example.invalid>\n\
From: Larkspur Lane Rentals <rent@larkspur.example>\n\
Date: Thu, 01 Oct 2026 10:00:00 +0000\n\
Subject: Rent received\n\
\n\
We received $1,850.00.\n\
\n\
From 1790000000000000002@xxx Mon Oct 12 08:15:00 +0000 2026\n\
Message-ID: <m2@example.invalid>\n\
From: Robin Example <robin@example.invalid>\n\
Date: Mon, 12 Oct 2026 08:15:00 +0000\n\
Subject: Fwd: old notes\n\
\n\
>From the archive: the deposit was $500.00.\n\
From what I can tell, nothing else changed.\n\
\n\
From now on, statements come monthly.\n\
>>From a quote of a quote.\n\
\n\
From 1790000000000000003@xxx Sat Oct 31 23:59:59 +0000 2026\n\
Message-ID: <m3@example.invalid>\n\
From: Juniper Power & Light <billing@juniper-power.example>\n\
Date: Sat, 31 Oct 2026 23:59:59 +0000\n\
Subject: Autopay scheduled\n\
\n\
Autopay of $84.12 on Nov 24.\n\
\n";

#[test]
fn mbox_reads_three_messages_with_from_lines_in_a_body() {
    let dir = TempDir::new().unwrap();
    for (name, text) in [("lf.mbox", THREE.to_owned()), ("crlf.mbox", crlf(THREE))] {
        let path = write(&dir, name, text);
        let mail: Vec<Mail> = all(&path).into_iter().map(Result::unwrap).collect();
        let ids: Vec<&str> = mail.iter().map(id).collect();
        assert_eq!(
            ids,
            [
                "<m1@example.invalid>",
                "<m2@example.invalid>",
                "<m3@example.invalid>"
            ],
            "{name}"
        );
        assert_eq!(
            mail[0].text,
            "From: Larkspur Lane Rentals <rent@larkspur.example>\n\
             Date: Thu, 01 Oct 2026 10:00:00 +0000\n\
             Subject: Rent received\n\
             \n\
             We received $1,850.00.\n"
        );
        assert_eq!(
            body(&mail[1]),
            "From the archive: the deposit was $500.00.\n\
             From what I can tell, nothing else changed.\n\
             \n\
             From now on, statements come monthly.\n\
             >From a quote of a quote.\n"
        );
        assert_eq!(body(&mail[2]), "Autopay of $84.12 on Nov 24.\n");
        assert!(mail.iter().all(|m| m.origin
            == Origin::Mail {
                file: path.clone(),
                message_id: id(m).into()
            }));
    }
}

#[test]
fn a_truncated_file_is_reported() {
    let dir = TempDir::new().unwrap();
    // A mailbox cut inside its last line.
    let cut = "From a@example.invalid Fri Nov 06 12:00:00 2026\n\
               Message-ID: <whole@example.invalid>\n\
               \n\
               Paid $10.00.\n\
               \n\
               From b@example.invalid Fri Nov 06 12:05:00 2026\n\
               Message-ID: <cut@example.invalid>\n\
               \n\
               Amount: $1,2";
    let path = write(&dir, "cut.mbox", cut);
    let items = all(&path);
    assert_eq!(items.len(), 2);
    assert_eq!(id(items[0].as_ref().unwrap()), "<whole@example.invalid>");
    let err = items[1].as_ref().unwrap_err();
    assert!(
        matches!(err, MailError::Truncated { at, .. } if at.n == 2
            && at.message_id.as_deref() == Some("<cut@example.invalid>")),
        "{err:?}"
    );
    assert_eq!(
        err.to_string(),
        "message 2 <cut@example.invalid> is cut short: the mailbox ends inside its last line"
    );

    // A multipart message cut before its closing boundary.
    let path = write(
        &dir,
        "parts.eml",
        "Message-ID: <parts@example.invalid>\n\
         Content-Type: multipart/alternative; boundary=b\n\
         \n\
         --b\n\
         Content-Type: text/plain\n\
         \n\
         Total: $40.00\n\
         --b\n\
         Content-Type: text/html\n\
         \n\
         <p>Total:\n",
    );
    let items = all(&path);
    assert!(
        matches!(&items[..], [Err(MailError::Truncated { what, .. })]
            if *what == "its last part has no closing boundary"),
        "{items:?}"
    );

    // A base64 body cut inside a group of four characters.
    let path = write(
        &dir,
        "b64.eml",
        "Message-ID: <b64cut@example.invalid>\n\
         Content-Transfer-Encoding: base64\n\
         \n\
         U3RhdGVtZW50IGJhbG\n",
    );
    let items = all(&path);
    assert!(
        matches!(&items[..], [Err(MailError::Truncated { what, .. })]
            if what.contains("base64")),
        "{items:?}"
    );
}

#[test]
fn a_message_over_the_limit_is_reported_and_the_next_one_read() {
    let dir = TempDir::new().unwrap();
    let line = "A".repeat(999) + "\n";
    let mut mbox = String::from(
        "From a@example.invalid Fri Nov 06 12:00:00 2026\n\
         Message-ID: <small@example.invalid>\n\
         \n\
         Paid $10.00.\n\
         \n\
         From b@example.invalid Fri Nov 06 12:05:00 2026\n\
         Message-ID: <big@example.invalid>\n\
         Content-Type: multipart/mixed; boundary=b\n\
         \n\
         --b\n\
         Content-Type: application/pdf\n\
         Content-Transfer-Encoding: base64\n\
         \n",
    );
    mbox.push_str(&line.repeat(MAX_MESSAGE_BYTES / line.len() + 1));
    mbox.push_str(
        "--b--\n\
         \n\
         From c@example.invalid Fri Nov 06 12:10:00 2026\n\
         Message-ID: <after@example.invalid>\n\
         \n\
         Paid $20.00.\n",
    );
    let path = write(&dir, "big.mbox", mbox);
    let items = all(&path);
    assert_eq!(items.len(), 3);
    assert_eq!(body(items[0].as_ref().unwrap()), "Paid $10.00.\n");
    let err = items[1].as_ref().unwrap_err();
    assert!(
        matches!(err, MailError::MessageTooLarge { at, max } if at.n == 2
            && at.message_id.as_deref() == Some("<big@example.invalid>")
            && *max == MAX_MESSAGE_BYTES),
        "{err:?}"
    );
    assert_eq!(
        err.to_string(),
        "message 2 <big@example.invalid> is larger than the 64 MiB a message may be, and was \
         not read"
    );
    assert_eq!(body(items[2].as_ref().unwrap()), "Paid $20.00.\n");
}

/// Caps far smaller than `LIMITS`, for files a test can write.
const SMALL: Limits = Limits {
    message: 64,
    mbox: 1024,
    messages: 2,
};

#[test]
fn each_cap_has_its_error() {
    let dir = TempDir::new().unwrap();
    // An .eml is one message: over its cap, it is not read further.
    let path = write(
        &dir,
        "long.eml",
        format!(
            "Message-ID: <long@example.invalid>\n\n{}\n",
            "x".repeat(100)
        ),
    );
    let items: Vec<_> = open(&path, None, SMALL).unwrap().collect();
    assert!(
        matches!(&items[..], [Err(MailError::MessageTooLarge { at, max: 64 })]
            if at.message_id.as_deref() == Some("<long@example.invalid>")),
        "{items:?}"
    );

    // A mailbox over its cap is refused whole.
    let path = write(&dir, "large.mbox", THREE.repeat(2));
    let err = open(&path, None, SMALL).unwrap_err();
    assert!(
        matches!(err, MailError::FileTooLarge { max: 1024 }),
        "{err:?}"
    );
    assert_eq!(
        err.to_string(),
        "the mailbox is larger than the 1024 bytes read"
    );

    // Past the cap on messages, the iteration ends.
    let limits = Limits {
        message: 1024,
        mbox: 4096,
        messages: 2,
    };
    let path = write(&dir, "three.mbox", THREE);
    let mut items = open(&path, None, limits).unwrap();
    assert_eq!(id(&items.next().unwrap().unwrap()), "<m1@example.invalid>");
    assert_eq!(id(&items.next().unwrap().unwrap()), "<m2@example.invalid>");
    let err = items.next().unwrap().unwrap_err();
    assert!(
        matches!(err, MailError::TooManyMessages { max: 2 }),
        "{err:?}"
    );
    assert_eq!(
        err.to_string(),
        "the mailbox holds more than 2 messages; those after the first 2 were not read"
    );
    assert!(items.next().is_none());

    // A line with no break is read no further than the cap.
    let path = write(
        &dir,
        "one-line.mbox",
        format!(
            "From a@example.invalid Fri Nov 06 12:00:00 2026\n{}",
            "y".repeat(900)
        ),
    );
    let items: Vec<_> = open(&path, None, limits).unwrap().collect();
    assert!(
        matches!(&items[..], [Err(MailError::Truncated { .. })]),
        "{items:?}"
    );
    let items: Vec<_> = open(&path, None, SMALL).unwrap().collect();
    assert!(
        matches!(&items[..], [Err(MailError::MessageTooLarge { .. })]),
        "{items:?}"
    );
}

#[test]
fn since_leaves_out_older_messages_only() {
    let dir = TempDir::new().unwrap();
    let mbox = "From a@example.invalid Wed Sep 30 23:00:00 2026\n\
                Message-ID: <september@example.invalid>\n\
                Date: Wed, 30 Sep 2026 23:00:00 +0000\n\
                \n\
                Paid $1.00.\n\
                \n\
                From b@example.invalid Thu Oct 01 01:00:00 2026\n\
                Message-ID: <october@example.invalid>\n\
                Date: Thu, 1 Oct 2026 01:00:00 +0900 (KST)\n\
                \n\
                Paid $2.00.\n\
                \n\
                From c@example.invalid Thu Oct 01 02:00:00 2026\n\
                Message-ID: <undated@example.invalid>\n\
                Date: sometime soon\n\
                \n\
                Paid $3.00.\n\
                \n\
                From d@example.invalid Tue Sep 15 09:00:00 2026\n\
                Message-ID: <old-and-big@example.invalid>\n\
                Date: Tue, 15 Sep 2026 09:00:00 GMT\n\
                \n\
                Paid $4.00, with a body far over the small cap on a message's size.\n\
                \n\
                From e@example.invalid Tue Sep 15 09:00:00 2026\n\
                Message-ID: <new-and-big@example.invalid>\n\
                Date: Tue, 15 Dec 2026 09:00:00 GMT\n\
                \n\
                Paid $5.00, with a body far over the small cap on a message's size.\n";
    let path = write(&dir, "dated.mbox", mbox);
    let since = NaiveDate::from_ymd_opt(2026, 10, 1);
    let limits = Limits {
        message: 128,
        mbox: 4096,
        messages: 10,
    };
    let items: Vec<_> = open(&path, since, limits).unwrap().collect();
    let shown: Vec<String> = (items.iter())
        .map(|item| match item {
            Ok(mail) => id(mail).to_owned(),
            Err(e) => e.to_string(),
        })
        .collect();
    // The date as written decides: 1 Oct at +0900 is 30 Sep in UTC, and is kept. A date that
    // does not read is kept; an older message is left out even when it is over the cap.
    assert_eq!(
        shown,
        [
            "<october@example.invalid>",
            "<undated@example.invalid>",
            "message 5 <new-and-big@example.invalid> is larger than the 128 bytes a message may \
             be, and was not read",
        ]
    );
    // Without `since`, all five.
    assert_eq!(open(&path, None, limits).unwrap().count(), 5);
}

#[test]
fn what_is_no_mail_is_refused() {
    let dir = TempDir::new().unwrap();
    let notes = write(&dir, "notes.txt", "From: a@example.invalid\n\nhi\n");
    assert!(matches!(messages(&notes, None), Err(MailError::NotMail)));
    assert!(!is_mail(&notes));
    assert!(is_mail(Path::new("All mail Including Spam and Trash.MBOX")));
    assert!(is_mail(Path::new("saved.eml")));

    let folder = dir.path().join("folder.mbox");
    fs::create_dir(&folder).unwrap();
    assert!(matches!(messages(&folder, None), Err(MailError::NotMail)));

    let missing = dir.path().join("missing.eml");
    assert!(matches!(messages(&missing, None), Err(MailError::Io(_))));

    let text = write(&dir, "text.mbox", "Dear Robin,\n\nFrom me to you.\n");
    let err = messages(&text, None).unwrap_err();
    assert!(matches!(err, MailError::NotMbox), "{err:?}");

    // Empty files hold no messages.
    assert!(all(&write(&dir, "empty.mbox", "")).is_empty());
    assert!(all(&write(&dir, "empty.eml", "")).is_empty());
}

#[test]
fn a_message_with_no_id_gets_one_from_its_bytes() {
    let dir = TempDir::new().unwrap();
    // Saved from a mailbox, with its `From ` line.
    let text = "From robin@example.invalid Fri Nov 06 12:00:00 2026\n\
                Subject: No id\n\
                \n\
                Paid $7.00.\n";
    let path = write(&dir, "no-id.eml", text);
    let mail = one(&path);
    assert_eq!(mail.text, "Subject: No id\n\nPaid $7.00.\n");
    let first = id(&mail).to_owned();
    assert!(
        first.starts_with("sha256:") && first.len() == 7 + 16,
        "{first}"
    );
    assert_eq!(id(&one(&path)), first);
    let other = write(&dir, "other.eml", text.replace("7.00", "8.00"));
    assert_ne!(id(&one(&other)), first);
}

#[test]
fn what_does_not_decode_is_reported() {
    let dir = TempDir::new().unwrap();
    let cases = [
        (
            "Message-ID: <x@example.invalid>\nContent-Type: multipart/mixed\n\nhi\n",
            "a multipart part names no boundary",
        ),
        (
            "Message-ID: <x@example.invalid>\nContent-Type: multipart/mixed; boundary=b\n\nhi\n",
            "no part starts with the boundary its header names",
        ),
        (
            "Message-ID: <x@example.invalid>\nContent-Transfer-Encoding: base64\n\nQQ==QQ==\n",
            "its base64 text does not decode",
        ),
        ("Just a line of text\n", "it has no header fields"),
    ];
    for (text, what) in cases {
        let path = write(&dir, "bad.eml", text);
        let items = all(&path);
        assert!(
            matches!(&items[..], [Err(MailError::Undecodable { what: w, .. })] if *w == what),
            "{text:?}: {items:?}"
        );
    }

    // Parts nested past `MAX_DEPTH`, which no stack overflows on.
    let mut text = String::from("Message-ID: <deep@example.invalid>\n");
    for level in 0..=MAX_DEPTH {
        text.push_str(&format!(
            "Content-Type: multipart/mixed; boundary=b{level}\n\n--b{level}\n"
        ));
    }
    text.push_str("Content-Type: text/plain\n\nToo deep: $1.00\n");
    for level in (0..=MAX_DEPTH).rev() {
        text.push_str(&format!("--b{level}--\n"));
    }
    let path = write(&dir, "deep.eml", text);
    let items = all(&path);
    assert!(
        matches!(&items[..], [Err(MailError::Undecodable { what, .. })]
            if *what == "its parts nest too deep"),
        "{items:?}"
    );
}

#[test]
fn parts_that_are_no_body_text_are_counted() {
    let dir = TempDir::new().unwrap();
    let path = write(
        &dir,
        "mixed.eml",
        b"Message-ID: <mixed@example.invalid>\n\
         Content-Type: multipart/mixed; boundary=b\n\
         \n\
         --b\n\
         \n\
         First part, with no header: $1.00\n\
         --b\n\
         Content-Type: image/jpeg\n\
         \n\
         not read\n\
         --b\n\
         Content-Type: text/plain; charset=utf-8\n\
         Content-Transfer-Encoding: x-uuencode\n\
         \n\
         not read either\n\
         --b\n\
         Content-Type: message/rfc822\n\
         \n\
         Subject: forwarded\n\
         \n\
         not read: $3.00\n\
         --b\n\
         Content-Type: text/plain; charset=windows-1252\n\
         \n\
         Last part: \x80 5.00\n\
         --b--\n",
    );
    let mail = one(&path);
    assert_eq!(
        body(&mail),
        "First part, with no header: $1.00\n\nLast part: \u{20ac} 5.00\n"
    );
    assert_eq!(mail.attachments, 3);
}
