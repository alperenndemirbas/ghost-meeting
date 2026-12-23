"""The Slack side of face registration: /kayit, consent, /verilerimi-sil.

Slack only carries text and clicks. The face itself is recorded on our own
page (registration_page.py) and never goes through Slack.
"""

from collections.abc import Callable, Mapping

from ghost_meeting.registration import TICKET_LIFETIME, Registrations

COMMAND_REGISTER = "/kayit"
COMMAND_DELETE = "/verilerimi-sil"
ACTION_CONSENT = "registration_consent"
ACTION_DECLINE = "registration_decline"

CONSENT_TEXT = (
    "*Yüz tanıma kaydı için açık rızanızı istiyoruz*\n"
    "• *Neden:* Odaya girdiğinizde sizi tanıyıp rezervasyonu adınıza yapabilmek için.\n"
    "• *Ne saklanır:* Adınız, e-postanız, Slack kimliğiniz, rıza zamanınız ve yüzünüzden çıkarılan "
    "sayısal vektör. Fotoğraf ve video saklanmaz.\n"
    "• *Nerede:* Yalnızca oda sisteminin çalıştığı bilgisayarda. Slack'e veya başka bir "
    "servise gönderilmez.\n"
    f"• *Vazgeçerseniz:* `{COMMAND_DELETE}` yazın, kaydınız hemen silinir.\n"
    "Katılmak zorunda değilsiniz; kayıt olmadan da odayı kullanabilirsiniz."
)

Handlers = dict[str, Callable[..., None]]


def registration_handlers(
    registrations: Registrations, links: Callable[[str], Mapping[str, str]]
) -> tuple[Handlers, Handlers]:
    """The button handlers and the command handlers, ready for start_slack_listener.

    `links` turns a ticket's token into {label: address of the page}.
    """

    # Slack wants an answer within 3 s, so every handler calls ack() first.
    # `respond` messages are only visible to the person who typed or clicked.

    def ask_consent(ack: Callable[[], None], respond: Callable[..., None]) -> None:
        ack()
        respond(
            text="Yüz tanıma kaydı için açık rızanızı istiyoruz.",
            blocks=[
                {"type": "section", "text": {"type": "mrkdwn", "text": CONSENT_TEXT}},
                {
                    "type": "actions",
                    "elements": [
                        _button("Kabul ediyorum", ACTION_CONSENT),
                        _button("Vazgeç", ACTION_DECLINE),
                    ],
                },
            ],
        )

    def give_link(ack: Callable[[], None], body: dict, respond: Callable[..., None]) -> None:
        ack()

        def confirm() -> None:
            respond(
                replace_original=True,
                text=f"✅ Kaydınız tamamlandı. Silmek için `{COMMAND_DELETE}` yazabilirsiniz.",
            )

        user = body["user"]
        token = registrations.open(user["id"], user.get("name", ""), on_done=confirm)
        minutes = int(TICKET_LIFETIME.total_seconds() // 60)
        lines = [f"• <{url}|{label}>" for label, url in links(token).items()]
        respond(
            replace_original=True,
            text="Teşekkürler. Yüzünüzü kaydetmek için bağlantıyı açın:\n"
            + "\n".join(lines)
            + f"\n\nBağlantı size özeldir, {minutes} dakika geçerlidir. Oda sistemiyle aynı "
            "Wi-Fi ağında olmalısınız. Tarayıcı bir güvenlik uyarısı gösterecek; bu, sayfayı "
            "kendi bilgisayarımız sunduğu için beklenen bir durumdur, devam edin.",
        )

    def decline(ack: Callable[[], None], respond: Callable[..., None]) -> None:
        ack()
        respond(replace_original=True, text="Tamam, hiçbir veri kaydedilmedi.")

    def delete(ack: Callable[[], None], body: dict, respond: Callable[..., None]) -> None:
        ack()
        if registrations.withdraw(body["user_id"]):
            respond(text="🗑️ Yüz veriniz ve kaydınız silindi.")
        else:
            respond(text="Size ait bir kayıt bulunamadı, silinecek veri yok.")

    return (
        {ACTION_CONSENT: give_link, ACTION_DECLINE: decline},
        {COMMAND_REGISTER: ask_consent, COMMAND_DELETE: delete},
    )


def _button(label: str, action_id: str) -> dict:
    return {
        "type": "button",
        "text": {"type": "plain_text", "text": label},
        "action_id": action_id,
    }
