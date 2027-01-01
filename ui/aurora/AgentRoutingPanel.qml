import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "components"

ColumnLayout {
    id: panel
    objectName: "agentRoutingPanel"
    required property var backend

    readonly property var s: backend ? backend.state : ({})
    readonly property var c: s.commands || ({})
    readonly property var routing: (s && s.agentRouting && typeof s.agentRouting === "object") ? s.agentRouting : ({})
    readonly property string mode: String(routing.mode || "auto")
    readonly property string pinnedRoute: String(routing.pinnedRoute || "")
    readonly property string activeRoute: String(routing.activeRoute || "")
    readonly property string activeRouteLabel: String(routing.activeRouteLabel || "")
    readonly property string activeModel: String(routing.activeModel || "")
    readonly property string activeModelLabel: String(routing.activeModelLabel || activeModel)
    readonly property string fallbackNotice: String(routing.fallbackNotice || "").trim()
    readonly property string visionNotice: String(routing.visionNotice || "").trim()
    property string dismissedVisionNotice: ""
    readonly property bool showVisionNotice: visionNotice.length > 0 && visionNotice !== dismissedVisionNotice
    onVisionNoticeChanged: if (visionNotice.length === 0) dismissedVisionNotice = ""
    readonly property bool sttHasOpenAIKey: !!routing.sttHasOpenAIKey
    readonly property bool hasLegacyDecisionKey: !!routing.hasLegacyDecisionKey
    readonly property bool probingCli: !!routing.probingCli
    readonly property bool canEdit: s.commandsSupported === true && !c.busy
    readonly property bool compact: width < 760
    property int cooldownTick: 0
    property bool _cooldownRefreshSent: false
    property bool diagCopied: false

    readonly property bool hasActiveCooldown: {
        var list = routes || []
        for (var i = 0; i < list.length; ++i) {
            if (Number((list[i] && list[i].cooldownRemainingS) || 0) > 0) return true
        }
        return false
    }

    onRoutingChanged: {
        cooldownTick = 0
        _cooldownRefreshSent = false
    }

    onVisibleChanged: {
        if (visible && backend && typeof backend.refreshAgentRoutesIfStale === "function") {
            backend.refreshAgentRoutesIfStale()
        }
    }

    Timer {
        id: cooldownTimer
        objectName: "agentCooldownTimer"
        interval: 1000
        repeat: true
        running: panel.visible && panel.hasActiveCooldown
        onTriggered: {
            panel.cooldownTick += 1
            if (panel._cooldownRefreshSent) return
            var list = panel.routes || []
            for (var i = 0; i < list.length; ++i) {
                var item = list[i]
                if (item && Number(item.cooldownRemainingS || 0) > 0 && panel.liveCooldownS(item) <= 0) {
                    panel._cooldownRefreshSent = true
                    if (panel.backend && typeof panel.backend.refreshAgentRoutes === "function") {
                        panel.backend.refreshAgentRoutes()
                    }
                    break
                }
            }
        }
    }

    Timer {
        id: diagCopiedTimer
        interval: 1600
        repeat: false
        onTriggered: panel.diagCopied = false
    }

    readonly property var routes: (routing.routes && routing.routes.length)
        ? routing.routes
        : [
            {
                id: "openai_sub", rank: 1, label: "OpenAI Subscription (Codex CLI)", shortLabel: "Codex",
                tier: "subscription", tierBadge: "SUBSCRIPTION", enabled: true, paid: false,
                paidOptIn: false, allowPaidFallback: false, model: "gpt-6.1-terra",
                models: [{id: "gpt-6.1-terra", label: "gpt-6.1-terra"}, {id: "gpt-6.2-sol", label: "gpt-6.2-sol"}, {id: "gpt-6.3-astra", label: "gpt-6.3-astra"}],
                capabilities: "Dual-monitor vision, batching & annotations (read-only planner)",
                authKind: "cli", hasCredential: true, authDetail: "Preview mode · Sign in via Codex CLI on Windows",
                quotaRemainingPct: -1, quotaResetIso: "", status: "ready", statusLabel: "Ready",
                cooldownRemainingS: 0, lastError: "",
                promoCreditUsd: 0, promoExpiry: "", promoRemainingUsd: 0, spendingLimitUsd: 0,
                estimatedSpendUsd: 0, billedSpendUsd: 0, promoUsedUsd: 0, calls: 0, inputTokens: 0, outputTokens: 0
            },
            {
                id: "antigravity_sub", rank: 2, label: "Antigravity Subscription (agy CLI)", shortLabel: "Antigravity",
                tier: "subscription", tierBadge: "SUBSCRIPTION", enabled: true, paid: false,
                paidOptIn: false, allowPaidFallback: false, model: "gemini-helium-high",
                models: [{id: "gemini-helium-high", label: "Helium High"}, {id: "gemini-helium-medium", label: "Helium Medium"}],
                capabilities: "Text, UI controls & local OCR (zero API cost)",
                authKind: "cli", hasCredential: true, authDetail: "Preview mode · Antigravity account quota",
                quotaRemainingPct: 75, quotaResetIso: "", status: "ready", statusLabel: "Ready",
                cooldownRemainingS: 0, lastError: "",
                promoCreditUsd: 0, promoExpiry: "", promoRemainingUsd: 0, spendingLimitUsd: 0,
                estimatedSpendUsd: 0, billedSpendUsd: 0, promoUsedUsd: 0, calls: 0, inputTokens: 0, outputTokens: 0
            },
            {
                id: "gemini_free", rank: 3, label: "Gemini Free API", shortLabel: "Gemini Free",
                tier: "free_api", tierBadge: "FREE API", enabled: true, paid: false,
                paidOptIn: false, allowPaidFallback: false, model: "gemini-3.5-flash-lite",
                models: [{id: "gemini-3.5-flash-lite", label: "Gemini 3.5 Flash-Lite"}, {id: "gemini-3.5-flash", label: "Gemini 3.5 Flash"}],
                capabilities: "Vision, batching & annotations · Free-tier project key",
                authKind: "api_key", hasCredential: false, authDetail: "Separate from Paid Gemini key",
                quotaRemainingPct: -1, quotaResetIso: "", status: "unavailable", statusLabel: "Key needed",
                cooldownRemainingS: 0, lastError: "",
                promoCreditUsd: 0, promoExpiry: "", promoRemainingUsd: 0, spendingLimitUsd: 0,
                estimatedSpendUsd: 0, billedSpendUsd: 0, promoUsedUsd: 0, calls: 0, inputTokens: 0, outputTokens: 0
            },
            {
                id: "gemini_paid", rank: 4, label: "Gemini Paid API", shortLabel: "Gemini Paid",
                tier: "paid_api", tierBadge: "PAID · OPT-IN", enabled: false, paid: true,
                paidOptIn: false, allowPaidFallback: false, model: "gemini-helium",
                models: [{id: "gemini-helium", label: "Gemini Helium"}, {id: "gemini-4-neon", label: "Gemini 4 Neon"}],
                capabilities: "Vision, batching & annotations · Paid project key",
                authKind: "api_key", hasCredential: false, authDetail: "Separate from Free Gemini key",
                quotaRemainingPct: -1, quotaResetIso: "", status: "disabled", statusLabel: "Opt-in required",
                cooldownRemainingS: 0, lastError: "",
                promoCreditUsd: 0, promoExpiry: "", promoRemainingUsd: 0, spendingLimitUsd: 5.0,
                estimatedSpendUsd: 0, billedSpendUsd: 0, promoUsedUsd: 0, calls: 0, inputTokens: 0, outputTokens: 0
            },
            {
                id: "openai_paid", rank: 5, label: "OpenAI Paid API", shortLabel: "OpenAI Paid",
                tier: "paid_api", tierBadge: "PAID · OPT-IN", enabled: false, paid: true,
                paidOptIn: false, allowPaidFallback: false, model: "gpt-6.1-terra",
                models: [{id: "gpt-6.1-terra", label: "gpt-6.1-terra"}, {id: "gpt-6.2-sol", label: "gpt-6.2-sol"}, {id: "gpt-6.3-astra", label: "gpt-6.3-astra"}],
                capabilities: "Dual-monitor vision, batching & annotations · Dedicated Agent key",
                authKind: "api_key", hasCredential: false, authDetail: "Separate from Dictation STT key",
                quotaRemainingPct: -1, quotaResetIso: "", status: "disabled", statusLabel: "Opt-in required",
                cooldownRemainingS: 0, lastError: "",
                promoCreditUsd: 0, promoExpiry: "", promoRemainingUsd: 0, spendingLimitUsd: 5.0,
                estimatedSpendUsd: 0, billedSpendUsd: 0, promoUsedUsd: 0, calls: 0, inputTokens: 0, outputTokens: 0
            }
        ]

    spacing: 13

    function modelIndex(models, currentId) {
        if (!models || !models.length) return 0
        for (var i = 0; i < models.length; ++i) {
            if (models[i].id === currentId) return i
        }
        return 0
    }

    function firstEnabledRouteId() {
        for (var i = 0; i < routes.length; ++i) {
            if (routes[i].enabled) return routes[i].id
        }
        return routes.length ? routes[0].id : "openai_sub"
    }

    function liveCooldownS(item) {
        if (!item) return 0
        var base = Math.round(Number(item.cooldownRemainingS || 0))
        if (base <= 0) return 0
        return Math.max(0, base - panel.cooldownTick)
    }

    function telemetryText(item) {
        if (!item) return ""
        var succ = Number(item.recentSuccesses || 0)
        var fail = Number(item.recentFailures || 0)
        var total = succ + fail
        if (total <= 0) return ""
        var parts = []
        var avgMs = Number(item.avgLatencyMs || item.lastLatencyMs || 0)
        if (avgMs > 0) {
            parts.push("Avg " + (avgMs >= 1000 ? (avgMs / 1000).toFixed(1) + "s" : Math.round(avgMs) + "ms"))
        }
        var pct = Number(item.successRatePct)
        if (!isNaN(pct) && pct >= 0) {
            parts.push(Math.round(pct) + "% ok (" + total + ")")
        } else {
            parts.push(Math.round((succ / total) * 100) + "% ok (" + total + ")")
        }
        return parts.join(" · ")
    }

    function statusStyle(item) {
        if (!item) return { bg: "#ECEFF7", border: "#CFD7EA", fg: "#516080" }
        var key = String(item.status || "").toLowerCase()
        var lbl = String(item.statusLabel || "").toLowerCase()
        if (lbl.indexOf("checking") >= 0 || (panel.probingCli && String(item.authKind || "").indexOf("cli") === 0 && !item.hasCredential)) {
            return { bg: "#E6EEFF", border: "#B7CCFA", fg: "#1A4BB8" }
        }
        if (key === "tier_unconfirmed" || key === "rate_limited" || key === "cooldown" || panel.liveCooldownS(item) > 0) {
            return { bg: "#FFF1D4", border: "#E8BC6E", fg: "#8A4F04" }
        }
        if (key === "credit_exhausted" || key === "quota_exhausted" || key === "budget_reached" || key === "ledger_unavailable" || key === "auth_failed") {
            return { bg: "#FFE5EA", border: "#F0A5B4", fg: "#A91E37" }
        }
        var trulyReady = key === "ready" && !!item.hasCredential && !!item.enabled
                         && (!item.paid || !!item.paidOptIn)
                         && lbl.indexOf("not signed") < 0 && lbl.indexOf("opt-in") < 0
                         && lbl.indexOf("key needed") < 0 && lbl.indexOf("disabled") < 0
                         && lbl.indexOf("not installed") < 0 && lbl.indexOf("not checked") < 0
        if (trulyReady) {
            return { bg: "#D2F4E8", border: "#9ADAC4", fg: "#0B664F" }
        }
        if (lbl.indexOf("key needed") >= 0 || lbl.indexOf("no key") >= 0) {
            return { bg: "#EBF0FA", border: "#C4D1EB", fg: "#3F547D" }
        }
        return { bg: "#F1F3F8", border: "#D5DCEB", fg: "#5D6982" }
    }

    function tierStyle(tier) {
        var key = String(tier || "").toLowerCase()
        if (key === "subscription") {
            return { bg: "#DCEEFF", border: "#B2D2FA", fg: "#0D4E9E" }
        }
        if (key === "free_api") {
            return { bg: "#D6F5EA", border: "#A6DFC9", fg: "#0C654C" }
        }
        return { bg: "#FCEAD0", border: "#E9C489", fg: "#8A4F04" }
    }

    function fmtUsd(val) {
        var n = Number(val || 0)
        return "$" + (isNaN(n) ? "0.00" : n.toFixed(2))
    }

    // 1. Top Active Route & Failover Summary Card
    GlassCard {
        objectName: "agentRoutingSummaryCard"
        Layout.fillWidth: true
        tint: "#EAF1FF"
        implicitHeight: summaryCol.implicitHeight + 34

        ColumnLayout {
            id: summaryCol
            anchors.fill: parent
            anchors.margins: 17
            spacing: 11

            RowLayout {
                Layout.fillWidth: true
                spacing: 10
                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    spacing: 2
                    Label {
                        text: "Desktop Agent AI Providers"
                        font.pixelSize: 19
                        font.bold: true
                        color: Theme.text
                    }
                    Label {
                        Layout.fillWidth: true
                        wrapMode: Text.Wrap
                        font.pixelSize: 12
                        color: Theme.muted
                        text: "Rank subscriptions, free API, and opt-in paid APIs for automatic failover. Paid APIs stay off by default; Dictation STT routing stays separate."
                    }
                }
                Rectangle {
                    objectName: "agentRoutingActivePill"
                    implicitHeight: 30
                    implicitWidth: Math.min(280, activePillRow.implicitWidth + 22)
                    radius: 15
                    color: panel.activeRoute ? "#D4F5EA" : "#EEF2FB"
                    border.width: 1
                    border.color: panel.activeRoute ? "#9BDAC4" : "#CFD8EE"
                    RowLayout {
                        id: activePillRow
                        anchors.centerIn: parent
                        spacing: 6
                        Rectangle {
                            width: 8; height: 8; radius: 4
                            color: panel.activeRoute ? Theme.success : Theme.warning
                        }
                        Label {
                            text: panel.activeRoute && panel.activeRouteLabel
                                  ? (panel.activeRouteLabel + (panel.activeModelLabel ? " · " + panel.activeModelLabel : ""))
                                  : "No active route ready"
                            textFormat: Text.PlainText
                            font.pixelSize: 12
                            font.bold: true
                            color: panel.activeRoute ? "#0B644D" : Theme.muted
                            elide: Text.ElideRight
                        }
                    }
                }
            }

            Flow {
                Layout.fillWidth: true
                spacing: 8

                GlassButton {
                    objectName: "agentRoutingModeAuto"
                    text: "Auto ranked failover"
                    primary: panel.mode !== "pinned"
                    implicitHeight: 34
                    enabled: panel.canEdit
                    onClicked: if (typeof panel.backend.setAgentRoutingMode === "function") panel.backend.setAgentRoutingMode("auto", "")
                }
                GlassButton {
                    objectName: "agentRoutingModePinned"
                    text: "Pin single route"
                    primary: panel.mode === "pinned"
                    implicitHeight: 34
                    enabled: panel.canEdit
                    onClicked: if (typeof panel.backend.setAgentRoutingMode === "function") {
                        panel.backend.setAgentRoutingMode("pinned", panel.pinnedRoute || panel.activeRoute || panel.firstEnabledRouteId())
                    }
                }
                GlassButton {
                    objectName: "refreshAgentRoutesButton"
                    text: "Refresh status"
                    implicitHeight: 34
                    enabled: panel.s.commandsSupported === true
                    onClicked: if (typeof panel.backend.refreshAgentRoutes === "function") panel.backend.refreshAgentRoutes()
                }
                GlassButton {
                    objectName: "copyAgentDiagnosticsButton"
                    text: panel.diagCopied ? "Copied ✓" : "Copy diagnostics"
                    implicitHeight: 34
                    enabled: panel.s.commandsSupported === true
                    onClicked: {
                        if (panel.backend && typeof panel.backend.copyDiagnosticReport === "function"
                                && panel.backend.copyDiagnosticReport()) {
                            panel.diagCopied = true
                            diagCopiedTimer.restart()
                        }
                    }
                }
            }

            // Dismissible Fallback Reason Banner
            Rectangle {
                id: fallbackBanner
                objectName: "agentRoutingFallbackBanner"
                visible: panel.fallbackNotice.length > 0
                Layout.fillWidth: true
                implicitHeight: Math.ceil(fallbackBannerRow.implicitHeight) + 16
                radius: 12
                color: "#FFF6E5"
                border.width: 1.2
                border.color: "#E8BA6B"

                RowLayout {
                    id: fallbackBannerRow
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.leftMargin: 11
                    anchors.rightMargin: 9
                    spacing: 8

                    Rectangle {
                        implicitHeight: 20
                        implicitWidth: failoverChipText.implicitWidth + 14
                        radius: 10
                        color: "#FBE0AE"
                        border.width: 1
                        border.color: "#E7B966"
                        Text {
                            id: failoverChipText
                            anchors.centerIn: parent
                            text: "FAILOVER"
                            font.family: Theme.fontFamily
                            font.pixelSize: 10
                            font.bold: true
                            font.letterSpacing: 0.6
                            color: "#8A4F04"
                        }
                    }

                    Label {
                        objectName: "agentRoutingFallbackText"
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        wrapMode: Text.Wrap
                        textFormat: Text.PlainText
                        font.pixelSize: 12
                        font.weight: Font.Medium
                        color: "#6B3C04"
                        text: panel.fallbackNotice
                    }

                    GlassButton {
                        objectName: "dismissAgentFallbackButton"
                        text: "Dismiss"
                        implicitHeight: 28
                        implicitWidth: 74
                        leftPadding: 8; rightPadding: 8; topPadding: 3; bottomPadding: 3
                        onClicked: if (typeof panel.backend.dismissAgentFallbackNotice === "function") panel.backend.dismissAgentFallbackNotice()
                    }
                }
            }

            // Calm Vision Capability Hint Banner (when visual task fell back to text/OCR route)
            Rectangle {
                id: visionBanner
                objectName: "agentRoutingVisionBanner"
                visible: panel.showVisionNotice
                Layout.fillWidth: true
                implicitHeight: Math.ceil(visionBannerRow.implicitHeight) + 16
                radius: 12
                color: "#F2F1FF"
                border.width: 1.2
                border.color: "#C4BFF6"

                RowLayout {
                    id: visionBannerRow
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.leftMargin: 11
                    anchors.rightMargin: 9
                    spacing: 8

                    Rectangle {
                        implicitHeight: 20
                        implicitWidth: visionChipText.implicitWidth + 14
                        radius: 10
                        color: "#E6E2FF"
                        border.width: 1
                        border.color: "#C4BFF6"
                        Text {
                            id: visionChipText
                            anchors.centerIn: parent
                            text: "VISION"
                            font.family: Theme.fontFamily
                            font.pixelSize: 10
                            font.bold: true
                            font.letterSpacing: 0.6
                            color: "#4E3FA8"
                        }
                    }

                    Label {
                        objectName: "agentRoutingVisionText"
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        wrapMode: Text.Wrap
                        textFormat: Text.PlainText
                        font.pixelSize: 12
                        font.weight: Font.Medium
                        color: "#2B2A5A"
                        text: panel.visionNotice
                    }

                    GlassButton {
                        objectName: "dismissAgentVisionButton"
                        text: "Dismiss"
                        implicitHeight: 28
                        implicitWidth: 74
                        leftPadding: 8; rightPadding: 8; topPadding: 3; bottomPadding: 3
                        onClicked: {
                            panel.dismissedVisionNotice = panel.visionNotice
                            if (panel.backend && typeof panel.backend.dismissVisionNotice === "function") {
                                panel.backend.dismissVisionNotice()
                            } else if (panel.backend && typeof panel.backend.dismissAgentVisionNotice === "function") {
                                panel.backend.dismissAgentVisionNotice()
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Five Ranked Provider Route Cards
    Repeater {
        model: panel.routes
        delegate: GlassCard {
            id: routeCard
            required property var modelData
            required property int index
            readonly property bool isActive: modelData.id === panel.activeRoute
            readonly property bool isPaid: !!modelData.paid
            readonly property bool hasDedicatedKey: modelData.hasDedicatedKey === undefined ? !!modelData.hasCredential : !!modelData.hasDedicatedKey
            readonly property bool isGemini: modelData.id === "gemini_free" || modelData.id === "gemini_paid"
            readonly property bool isCli: String(modelData.authKind || "").indexOf("cli") === 0
            readonly property bool isPinnedRoute: panel.mode === "pinned" && panel.pinnedRoute === modelData.id
            readonly property int currentCooldownS: panel.liveCooldownS(modelData)
            readonly property bool inCooldown: currentCooldownS > 0 || modelData.status === "rate_limited" || modelData.status === "cooldown"
            readonly property var st: panel.statusStyle(modelData)
            readonly property var ts: panel.tierStyle(modelData.tier)
            readonly property real spendLimit: Math.max(0, Number(modelData.spendingLimitUsd || 0))
            readonly property real billedSpend: Math.max(0, Number(modelData.billedSpendUsd || 0))
            readonly property real spendRatio: spendLimit > 0 ? Math.min(1.0, billedSpend / spendLimit) : 0

            objectName: "agentRouteCard-" + modelData.id
            Layout.fillWidth: true
            tint: isActive ? "#E6F3FF" : (isPaid && !modelData.paidOptIn ? "#F6F7FB" : "#FAFCFF")
            implicitHeight: routeCol.implicitHeight + 32

            ColumnLayout {
                id: routeCol
                anchors.fill: parent
                anchors.margins: 16
                spacing: 10

                // Row 1: Priority ordinal, route name, tier badge, live status + cooldown reset, reorder, enable
                GridLayout {
                    Layout.fillWidth: true
                    columns: width < routeActions.implicitWidth + 418 ? 1 : 2
                    columnSpacing: 9
                    rowSpacing: 8

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 9
                        Rectangle {
                            implicitWidth: 34
                            implicitHeight: 34
                            radius: 11
                            color: "#E0E9FF"
                            border.width: 1
                            border.color: "#C5D5FC"
                            Label {
                                anchors.centerIn: parent
                                text: String(modelData.rank || (index + 1))
                                color: Theme.accent
                                font.pixelSize: 15
                                font.weight: Font.DemiBold
                            }
                        }

                        ColumnLayout {
                            Layout.fillWidth: true
                            Layout.minimumWidth: 120
                            spacing: 3
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 6
                                Label {
                                    text: modelData.label || modelData.id
                                    textFormat: Text.PlainText
                                    font.pixelSize: 15
                                    font.bold: true
                                    color: Theme.text
                                    elide: Text.ElideRight
                                    Layout.fillWidth: true
                                    Layout.minimumWidth: 0
                                }
                                Rectangle {
                                    implicitHeight: 20
                                    implicitWidth: tierLabel.implicitWidth + 12
                                    radius: 10
                                    color: routeCard.ts.bg
                                    border.width: 1
                                    border.color: routeCard.ts.border
                                    Text {
                                        id: tierLabel
                                        anchors.centerIn: parent
                                        text: modelData.tierBadge || (routeCard.isPaid ? "PAID · OPT-IN" : "FREE")
                                        font.family: Theme.fontFamily
                                        font.pixelSize: 10
                                        font.bold: true
                                        color: routeCard.ts.fg
                                    }
                                }
                                Rectangle {
                                    visible: routeCard.isActive
                                    implicitHeight: 20
                                    implicitWidth: activeTagText.implicitWidth + 12
                                    radius: 10
                                    color: "#D2F4E8"
                                    border.width: 1
                                    border.color: "#9ADAC4"
                                    Text {
                                        id: activeTagText
                                        anchors.centerIn: parent
                                        text: "ACTIVE"
                                        font.family: Theme.fontFamily
                                        font.pixelSize: 10
                                        font.bold: true
                                        color: "#0B664F"
                                    }
                                }
                            }
                            Label {
                                Layout.fillWidth: true
                                text: modelData.capabilities || ""
                                textFormat: Text.PlainText
                                font.pixelSize: 11
                                color: Theme.muted
                                elide: Text.ElideRight
                            }
                        }
                    }

                    RowLayout {
                        id: routeActions
                        Layout.alignment: Qt.AlignRight
                        spacing: 9
                        Rectangle {
                            objectName: "agentRouteStatus-" + modelData.id
                            implicitHeight: 24
                            implicitWidth: statusPillLabel.implicitWidth + 16
                            radius: 12
                            color: routeCard.st.bg
                            border.width: 1
                            border.color: routeCard.st.border
                            Text {
                                id: statusPillLabel
                                anchors.centerIn: parent
                                font.family: Theme.fontFamily
                                font.pixelSize: 11
                                font.weight: Font.DemiBold
                                color: routeCard.st.fg
                                text: {
                                    var base = String(modelData.statusLabel || modelData.status || "Unknown")
                                    if (panel.probingCli && routeCard.isCli && !modelData.hasCredential && base.toLowerCase().indexOf("checking") < 0) {
                                        return "Checking…"
                                    }
                                    var origCd = Number(modelData.cooldownRemainingS || 0)
                                    if (origCd > 0) {
                                        var liveCd = routeCard.currentCooldownS
                                        var cleanBase = base.replace(/\s*[·•-]?\s*\d+s\b/i, "").trim() || "Cooldown"
                                        return liveCd > 0 ? (cleanBase + " · " + liveCd + "s") : "Recovering…"
                                    }
                                    return base
                                }
                            }
                        }

                        GlassButton {
                            objectName: "testRouteButton-" + modelData.id
                            text: modelData.testing ? "Testing…" : routeCard.isGemini ? "Check" : "Test"
                            Accessible.name: routeCard.isGemini ? "Check model listing without generating text" : "Test " + modelData.label
                            implicitHeight: 28
                            implicitWidth: modelData.testing ? 78 : 56
                            leftPadding: 8; rightPadding: 8; topPadding: 3; bottomPadding: 3
                            enabled: panel.canEdit && !modelData.testing && (!routeCard.isPaid || !!modelData.paidOptIn)
                            onClicked: if (typeof panel.backend.testAgentRoute === "function") panel.backend.testAgentRoute(modelData.id)
                        }

                        GlassButton {
                            objectName: "resetCooldown-" + modelData.id
                            visible: routeCard.inCooldown || modelData.status === "credit_exhausted" || modelData.status === "quota_exhausted"
                            text: "Reset"
                            implicitHeight: 28
                            implicitWidth: 62
                            leftPadding: 8; rightPadding: 8; topPadding: 3; bottomPadding: 3
                            enabled: panel.canEdit
                            onClicked: if (typeof panel.backend.resetAgentRouteCooldown === "function") panel.backend.resetAgentRouteCooldown(modelData.id)
                        }

                        GlassButton {
                            objectName: "moveRouteUp-" + modelData.id
                            text: "↑"
                            Accessible.name: "Move " + modelData.label + " up"
                            implicitWidth: 32
                            implicitHeight: 30
                            leftPadding: 4; rightPadding: 4; topPadding: 2; bottomPadding: 2
                            enabled: panel.canEdit && index > 0
                            onClicked: if (typeof panel.backend.moveAgentRoute === "function") panel.backend.moveAgentRoute(modelData.id, -1)
                        }

                        GlassButton {
                            objectName: "moveRouteDown-" + modelData.id
                            text: "↓"
                            Accessible.name: "Move " + modelData.label + " down"
                            implicitWidth: 32
                            implicitHeight: 30
                            leftPadding: 4; rightPadding: 4; topPadding: 2; bottomPadding: 2
                            enabled: panel.canEdit && index < panel.routes.length - 1
                            onClicked: if (typeof panel.backend.moveAgentRoute === "function") panel.backend.moveAgentRoute(modelData.id, 1)
                        }

                        GlassButton {
                            objectName: "pinRoute-" + modelData.id
                            text: routeCard.isPinnedRoute ? "Pinned" : "Pin"
                            primary: routeCard.isPinnedRoute
                            implicitHeight: 30
                            implicitWidth: routeCard.isPinnedRoute ? 66 : 50
                            leftPadding: 8; rightPadding: 8; topPadding: 3; bottomPadding: 3
                            enabled: panel.canEdit && !!modelData.enabled && (!routeCard.isPaid || !!modelData.paidOptIn)
                            onClicked: {
                                if (typeof panel.backend.setAgentRoutingMode === "function") {
                                    if (routeCard.isPinnedRoute) {
                                        panel.backend.setAgentRoutingMode("auto", "")
                                    } else {
                                        panel.backend.setAgentRoutingMode("pinned", modelData.id)
                                    }
                                }
                            }
                        }

                        GlassSwitch {
                            objectName: "enableRoute-" + modelData.id
                            text: ""
                            Accessible.name: "Enable " + modelData.label
                            checked: !!modelData.enabled
                            enabled: panel.canEdit && (!routeCard.isPaid || !!modelData.paidOptIn || !!modelData.enabled)
                            onClicked: if (typeof panel.backend.setAgentRouteEnabled === "function") panel.backend.setAgentRouteEnabled(modelData.id, checked)
                        }
                    }
                }

                // Row 2: Model selector + Auth detail / Quota bar
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 10

                    Label { text: "Model"; font.pixelSize: 12; font.weight: Font.DemiBold; color: Theme.text }

                    GlassComboBox {
                        objectName: "routeModel-" + modelData.id
                        Layout.preferredWidth: 210
                        implicitHeight: 34
                        model: modelData.models || []
                        textRole: "label"
                        enabled: panel.canEdit && !modelData.testing && (modelData.models || []).length > 0
                        currentIndex: panel.modelIndex(modelData.models, modelData.model)
                        onActivated: {
                            var list = modelData.models || []
                            if (list[currentIndex] && typeof panel.backend.setAgentRouteModel === "function") {
                                panel.backend.setAgentRouteModel(modelData.id, list[currentIndex].id)
                            }
                        }
                    }

                    Label {
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        font.pixelSize: 12
                        color: modelData.hasCredential ? "#0B664F" : Theme.muted
                        textFormat: Text.PlainText
                        elide: Text.ElideRight
                        text: modelData.authDetail || (modelData.hasCredential ? "Connected" : "Sign-in required")
                    }

                    Label {
                        objectName: "routeTelemetry-" + modelData.id
                        readonly property string tText: panel.telemetryText(modelData)
                        visible: tText.length > 0
                        font.pixelSize: 11
                        font.weight: Font.DemiBold
                        color: "#3F578A"
                        textFormat: Text.PlainText
                        text: tText
                    }

                    Rectangle {
                        objectName: "routeTestResult-" + modelData.id
                        visible: !!(modelData.lastTestLabel && String(modelData.lastTestLabel).trim().length > 0)
                        implicitHeight: 22
                        implicitWidth: Math.min(260, routeTestResultLabel.implicitWidth + 16)
                        radius: 11
                        color: modelData.lastTestOk ? "#D2F4E8" : "#FFE5EA"
                        border.width: 1
                        border.color: modelData.lastTestOk ? "#9ADAC4" : "#F0A5B4"
                        Text {
                            id: routeTestResultLabel
                            anchors.centerIn: parent
                            width: Math.min(implicitWidth, parent.width - 12)
                            font.family: Theme.fontFamily
                            font.pixelSize: 11
                            font.weight: Font.DemiBold
                            color: modelData.lastTestOk ? "#0B664F" : "#A91E37"
                            elide: Text.ElideRight
                            text: (modelData.lastTestOk ? "✓ " : "✕ ") + String(modelData.lastTestLabel || "")
                        }
                    }
                }

                // Subscription quota bar (e.g. Antigravity agy usage remaining %)
                RowLayout {
                    visible: routeCard.isCli && Number(modelData.quotaRemainingPct) >= 0
                    Layout.fillWidth: true
                    spacing: 10
                    Label {
                        font.pixelSize: 11
                        font.weight: Font.DemiBold
                        color: Theme.muted
                        text: "Quota remaining: " + Math.round(Number(modelData.quotaRemainingPct || 0)) + "%"
                    }
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: 7
                        radius: 3.5
                        color: "#E3EAF8"
                        Rectangle {
                            width: Math.max(0, Math.min(parent.width, parent.width * (Number(modelData.quotaRemainingPct || 0) / 100.0)))
                            height: parent.height
                            radius: 3.5
                            color: Number(modelData.quotaRemainingPct || 0) <= 15 ? Theme.error
                                   : Number(modelData.quotaRemainingPct || 0) <= 35 ? Theme.warning : Theme.success
                        }
                    }
                    Label {
                        visible: !!(modelData.quotaResetIso && String(modelData.quotaResetIso).length > 0)
                        font.pixelSize: 11
                        color: Theme.muted
                        textFormat: Text.PlainText
                        text: "Resets " + String(modelData.quotaResetIso || "")
                    }
                }

                // Row 3: Separate API key entry & explicit opt-in import helpers (API routes only)
                RowLayout {
                    visible: modelData.authKind === "api_key"
                    Layout.fillWidth: true
                    spacing: 8

                    TextField {
                        id: routeKeyInput
                        objectName: "routeKeyInput-" + modelData.id
                        Layout.fillWidth: true
                        implicitHeight: 36
                        maximumLength: 256
                        echoMode: TextInput.Password
                        inputMethodHints: Qt.ImhSensitiveData | Qt.ImhNoPredictiveText
                        enabled: panel.canEdit && !modelData.testing
                        placeholderText: routeCard.hasDedicatedKey
                                         ? "Dedicated key saved · enter a new key to replace"
                                         : (modelData.id === "openai_paid" ? "Dedicated OpenAI Agent key (sk-…)"
                                            : modelData.id === "gemini_paid" ? "Dedicated Paid Gemini project key (AIza…)"
                                            : "Dedicated Free Gemini project key (AIza…)")
                        color: Theme.text
                        leftPadding: 11
                        background: Rectangle {
                            color: "white"
                            radius: 10
                            border.color: routeKeyInput.activeFocus ? Theme.accent : Theme.outline
                        }
                    }

                    GlassButton {
                        objectName: "saveRouteKey-" + modelData.id
                        text: "Save key"
                        primary: !routeCard.hasDedicatedKey && routeKeyInput.text.trim().length > 0
                        implicitHeight: 36
                        implicitWidth: 86
                        leftPadding: 10; rightPadding: 10
                        enabled: panel.canEdit && !modelData.testing && routeKeyInput.text.trim().length > 0
                        onClicked: {
                            if (typeof panel.backend.saveAgentRouteKey === "function"
                                    && panel.backend.saveAgentRouteKey(modelData.id, routeKeyInput.text.trim())) {
                                routeKeyInput.clear()
                            }
                        }
                    }

                    GlassButton {
                        objectName: "clearRouteKey-" + modelData.id
                        visible: !!routeCard.hasDedicatedKey
                        text: "Forget"
                        danger: true
                        implicitHeight: 36
                        implicitWidth: 74
                        leftPadding: 10; rightPadding: 10
                        enabled: panel.canEdit && !modelData.testing
                        onClicked: if (typeof panel.backend.clearAgentRouteKey === "function") panel.backend.clearAgentRouteKey(modelData.id)
                    }

                    GlassButton {
                        objectName: modelData.id === "openai_paid" ? "copySttKeyToAgentButton" : ("copySttKey-" + modelData.id)
                        visible: modelData.id === "openai_paid" && !routeCard.hasDedicatedKey && panel.sttHasOpenAIKey
                        text: "Copy key from Dictation"
                        implicitHeight: 36
                        leftPadding: 10; rightPadding: 10
                        enabled: panel.canEdit && !modelData.testing
                        onClicked: if (typeof panel.backend.copySttOpenAIKeyToAgent === "function") panel.backend.copySttOpenAIKeyToAgent()
                    }

                    GlassButton {
                        objectName: "importLegacyGemini-" + modelData.id
                        visible: (modelData.id === "gemini_free" || modelData.id === "gemini_paid") && !routeCard.hasDedicatedKey && panel.hasLegacyDecisionKey
                        text: "Import legacy key"
                        implicitHeight: 36
                        leftPadding: 10; rightPadding: 10
                        enabled: panel.canEdit && !modelData.testing
                        onClicked: if (typeof panel.backend.importLegacyGeminiKeyToAgent === "function") panel.backend.importLegacyGeminiKeyToAgent(modelData.id)
                    }
                }

                RowLayout {
                    visible: modelData.id === "gemini_free"
                    Layout.fillWidth: true
                    spacing: 8
                    GlassCheck {
                        objectName: modelData.id === "gemini_free" ? "confirmGeminiFreeTier" : ""
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        enabled: panel.canEdit && !!modelData.hasCredential && !modelData.testing
                        checked: !!modelData.freeTierConfirmed
                        text: "I checked that this key’s project shows Free Tier in Google AI Studio."
                        onClicked: {
                            if (!panel.backend.confirmGeminiFreeTier(checked))
                                checked = !!modelData.freeTierConfirmed
                        }
                    }
                    GlassButton {
                        objectName: modelData.id === "gemini_free" ? "checkGeminiPlan" : ""
                        text: "Check plan ↗"
                        Accessible.name: "Check project tier in Google AI Studio"
                        implicitHeight: 34
                        topPadding: 5; bottomPadding: 5
                        onClicked: panel.backend.googleHelp("key")
                    }
                }

                RowLayout {
                    visible: routeCard.isGemini
                    Layout.fillWidth: true
                    spacing: 8
                    Label {
                        objectName: "liveTestDescription-" + modelData.id
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        wrapMode: Text.Wrap
                        font.pixelSize: 12
                        color: "#46577D"
                        text: "Check only reads model details. Test live asks for “OK” without screen data. "
                              + (routeCard.isPaid ? "API charges may apply." : "Google may charge a billed project. Neither test verifies billing.")
                    }
                    GlassButton {
                        objectName: "generateTest-" + modelData.id
                        text: "Test live"
                        Accessible.name: "Test generation on " + modelData.label + ". API charges may apply."
                        enabled: panel.canEdit && !!modelData.hasCredential && !modelData.testing
                                 && (routeCard.isPaid ? !!modelData.paidOptIn && modelData.ledgerAvailable !== false
                                                     : !!modelData.freeTierConfirmed)
                        implicitHeight: 34
                        topPadding: 5; bottomPadding: 5
                        onClicked: panel.backend.testGeminiGeneration(modelData.id)
                    }
                }

                // Row 4: Paid Billing Protection & Promotional Credit Manager (Paid API routes only)
                Rectangle {
                    visible: routeCard.isPaid
                    Layout.fillWidth: true
                    implicitHeight: paidCol.implicitHeight + 22
                    radius: 12
                    color: "#FFFBF2"
                    border.width: 1
                    border.color: "#EBD5AA"

                    ColumnLayout {
                        id: paidCol
                        anchors.fill: parent
                        anchors.margins: 11
                        spacing: 8

                        GlassCheck {
                            objectName: "paidOptIn-" + modelData.id
                            Layout.fillWidth: true
                            checked: !!modelData.paidOptIn
                            enabled: panel.canEdit
                            text: "Opt in to paid API billing (disabled by default — usage charges may apply)"
                            onClicked: if (typeof panel.backend.setAgentPaidPolicy === "function") {
                                panel.backend.setAgentPaidPolicy(modelData.id, checked, checked ? !!modelData.allowPaidFallback : false)
                            }
                        }

                        GlassCheck {
                            objectName: "paidFallback-" + modelData.id
                            Layout.fillWidth: true
                            checked: !!modelData.allowPaidFallback
                            enabled: panel.canEdit && !!modelData.paidOptIn
                            text: "Allow automatic failover to this paid route when free and subscription routes are unavailable"
                            onClicked: if (typeof panel.backend.setAgentPaidPolicy === "function") {
                                panel.backend.setAgentPaidPolicy(modelData.id, !!modelData.paidOptIn, checked)
                            }
                        }

                        Flow {
                            Layout.fillWidth: true
                            spacing: 10

                            RowLayout {
                                spacing: 5
                                Label { text: "Promo ($)"; font.pixelSize: 11; font.weight: Font.DemiBold; color: Theme.text }
                                TextField {
                                    id: promoCreditField
                                    objectName: "promoCreditInput-" + modelData.id
                                    Layout.preferredWidth: 74
                                    implicitHeight: 32
                                    enabled: panel.canEdit
                                    text: Number(modelData.promoCreditUsd || 0).toFixed(2)
                                    placeholderText: "0.00"
                                    color: Theme.text
                                    leftPadding: 8
                                    background: Rectangle { color: "white"; radius: 8; border.color: promoCreditField.activeFocus ? Theme.accent : Theme.outline }
                                }
                            }

                            RowLayout {
                                spacing: 5
                                Label { text: "Expiry"; font.pixelSize: 11; font.weight: Font.DemiBold; color: Theme.text }
                                TextField {
                                    id: promoExpiryField
                                    objectName: "promoExpiryInput-" + modelData.id
                                    Layout.preferredWidth: 108
                                    implicitHeight: 32
                                    enabled: panel.canEdit
                                    text: String(modelData.promoExpiry || "")
                                    placeholderText: "YYYY-MM-DD"
                                    maximumLength: 10
                                    color: Theme.text
                                    leftPadding: 8
                                    background: Rectangle { color: "white"; radius: 8; border.color: promoExpiryField.activeFocus ? Theme.accent : Theme.outline }
                                }
                            }

                            RowLayout {
                                spacing: 5
                                Label { text: "Spend cap ($)"; font.pixelSize: 11; font.weight: Font.DemiBold; color: Theme.text }
                                TextField {
                                    id: spendingLimitField
                                    objectName: "spendingLimitInput-" + modelData.id
                                    Layout.preferredWidth: 74
                                    implicitHeight: 32
                                    enabled: panel.canEdit
                                    text: Number(modelData.spendingLimitUsd === undefined ? 5 : modelData.spendingLimitUsd).toFixed(2)
                                    placeholderText: "5.00"
                                    color: Theme.text
                                    leftPadding: 8
                                    background: Rectangle { color: "white"; radius: 8; border.color: spendingLimitField.activeFocus ? Theme.accent : Theme.outline }
                                }
                            }

                            GlassButton {
                                objectName: "saveBudget-" + modelData.id
                                text: "Save limits"
                                implicitHeight: 32
                                leftPadding: 10; rightPadding: 10; topPadding: 3; bottomPadding: 3
                                enabled: panel.canEdit
                                onClicked: if (typeof panel.backend.setAgentRouteBudget === "function") {
                                    panel.backend.setAgentRouteBudget(
                                        modelData.id,
                                        Number(promoCreditField.text || 0),
                                        promoExpiryField.text.trim(),
                                        Number(spendingLimitField.text || 0)
                                    )
                                }
                            }
                        }

                        Flow {
                            visible: !!modelData.budgetWarning || !!modelData.promoExpiringSoon
                            Layout.fillWidth: true
                            spacing: 6

                            Rectangle {
                                objectName: "routeBudgetWarning-" + modelData.id
                                visible: !!modelData.budgetWarning
                                implicitHeight: 22
                                implicitWidth: budgetWarnText.implicitWidth + 16
                                radius: 11
                                color: "#FFF1D4"
                                border.width: 1
                                border.color: "#E8BC6E"
                                Text {
                                    id: budgetWarnText
                                    anchors.centerIn: parent
                                    font.family: Theme.fontFamily
                                    font.pixelSize: 11
                                    font.weight: Font.DemiBold
                                    color: "#8A4F04"
                                    text: "Near spend cap (" + Math.round(Number(modelData.budgetUsagePct || Math.round(routeCard.spendRatio * 100))) + "%)"
                                }
                            }

                            Rectangle {
                                objectName: "routePromoExpiryWarning-" + modelData.id
                                visible: !!modelData.promoExpiringSoon
                                implicitHeight: 22
                                implicitWidth: promoWarnText.implicitWidth + 16
                                radius: 11
                                color: "#FFF1D4"
                                border.width: 1
                                border.color: "#E8BC6E"
                                Text {
                                    id: promoWarnText
                                    anchors.centerIn: parent
                                    font.family: Theme.fontFamily
                                    font.pixelSize: 11
                                    font.weight: Font.DemiBold
                                    color: "#8A4F04"
                                    text: Number(modelData.promoDaysLeft || 0) <= 0
                                          ? "Promo expires today"
                                          : ("Promo expires in " + Math.round(Number(modelData.promoDaysLeft || 0)) + "d")
                                }
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 10
                            ColumnLayout {
                                Layout.fillWidth: true
                                Layout.minimumWidth: 0
                                spacing: 4
                                Label {
                                    objectName: "routeSpendSummary-" + modelData.id
                                    Layout.fillWidth: true
                                    font.pixelSize: 11
                                    color: "#6B450A"
                                    textFormat: Text.PlainText
                                    elide: Text.ElideRight
                                    text: modelData.ledgerAvailable === false
                                          ? (modelData.pendingSpend ? "Usage unconfirmed · Check your provider balance" : "Spend tracking unavailable · Paid calls paused")
                                          : "Promo left: " + panel.fmtUsd(modelData.promoRemainingUsd)
                                          + "  ·  Billed est.: " + panel.fmtUsd(modelData.billedSpendUsd)
                                          + " / " + panel.fmtUsd(modelData.spendingLimitUsd)
                                          + "  ·  " + Number(modelData.calls || 0) + " calls"
                                }
                                Rectangle {
                                    Layout.fillWidth: true
                                    implicitHeight: 6
                                    radius: 3
                                    color: "#F3E3C2"
                                    Rectangle {
                                        width: Math.max(0, Math.min(parent.width, parent.width * routeCard.spendRatio))
                                        height: parent.height
                                        radius: 3
                                        color: routeCard.spendRatio >= 0.95 ? Theme.error
                                               : routeCard.spendRatio >= 0.80 ? Theme.warning : Theme.accent
                                    }
                                }
                            }
                            GlassButton {
                                objectName: "resetSpend-" + modelData.id
                                text: "Reset spend"
                                implicitHeight: 28
                                leftPadding: 9; rightPadding: 9; topPadding: 3; bottomPadding: 3
                                enabled: panel.canEdit && !modelData.testing && (!!modelData.pendingSpend || Number(modelData.calls || 0) > 0 || Number(modelData.estimatedSpendUsd || 0) > 0)
                                onClicked: if (typeof panel.backend.resetAgentRouteSpend === "function") panel.backend.resetAgentRouteSpend(modelData.id)
                            }
                        }
                    }
                }

                Label {
                    visible: !!(modelData.lastError && String(modelData.lastError).length > 0)
                    Layout.fillWidth: true
                    wrapMode: Text.Wrap
                    textFormat: Text.PlainText
                    font.pixelSize: 11
                    color: Theme.error
                    text: String(modelData.lastError || "")
                }
            }
        }
    }
}
