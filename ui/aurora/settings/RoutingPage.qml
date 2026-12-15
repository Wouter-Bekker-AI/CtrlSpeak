import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "../components"

SettingsScroll {
    id: screen
    required property var page
    readonly property var profiles: page.value("providerProfiles", [])
    readonly property var strategies: page.value("strategyChoices", [])
    readonly property var order: page.value("routeOrder", [])
    readonly property var visibleProfiles: order.length ? order.map(function(id) {
        return screen.profiles.find(function(profile) { return profile.id === id })
    }).filter(Boolean) : profiles
    Component.onCompleted: if (page.value("backend", "bundled") === "api") page.backend.action("refreshCapabilities")
    function display(value, fallback) { return value === undefined || value === null || value === "" ? fallback : String(value) }
    function ordinal(provider) {
        const position = order.indexOf(provider.id)
        return position >= 0 ? String(position + 1) : (provider.order ? String(provider.order) : "—")
    }
    function stateColor(state) {
        const label = String(state).toLowerCase()
        if (label === "ready" || label === "available with key") return "#167965"
        if (label === "starting" || label === "requires key" || label === "key required") return Theme.warning
        if (label === "unavailable") return Theme.error
        return Theme.muted
    }
    SettingsCard {
        SettingsHeading { text: "A clear path for your words" }
        SettingsText { text: page.value("capabilitiesStatus", "Refresh to check the configured gateway.") }
        GridLayout {
            Layout.fillWidth: true
            columns: screen.width > 650 ? 2 : 1
            columnSpacing: 16
            SettingsCombo {
                objectName: "routingPresetSelector"
                fieldLabel: "Provider route preset"
                model: screen.strategies
                textRole: "label"
                currentIndex: page.optionIndex(model, "id", page.value("providerStrategy", "server-default"))
                onActivated: page.backend.saveBackend({providerStrategy: model[currentIndex].id})
            }
            GlassButton {
                objectName: "refreshRoutingButton"
                text: "Refresh gateway"
                primary: true
                onClicked: page.backend.action("refreshCapabilities")
            }
        }
        SettingsText {
            text: screen.order.length ? "Provider order follows the selected route. Availability comes from the last accepted gateway response." : "Gateway default · the server decides provider order. No authenticated order has been reported."
        }
    }
    GridLayout {
        Layout.fillWidth: true
        columns: screen.width > 820 ? 2 : 1
        columnSpacing: 16
        rowSpacing: 16
        ColumnLayout {
            Layout.fillWidth: true
            Layout.preferredWidth: 580
            Layout.alignment: Qt.AlignTop
            spacing: 14
            Repeater {
                model: screen.visibleProfiles
                delegate: SettingsCard {
                    required property var modelData
                    padding: 20
                    RowLayout {
                        Layout.fillWidth: true
                        Rectangle {
                            implicitWidth: 36; implicitHeight: 36; radius: 12
                            color: "#E0E9FF"
                            border.color: "#C5D5FC"
                            Label { anchors.centerIn: parent; text: screen.ordinal(modelData); color: Theme.accent; font.pixelSize: 15; font.weight: Font.DemiBold }
                        }
                        ColumnLayout {
                            Layout.fillWidth: true; spacing: 3
                            SettingsHeading { text: screen.display(modelData.label, modelData.id); font.pixelSize: 16 }
                            SettingsText { text: [modelData.model, modelData.device].filter(Boolean).join(" · "); font.pixelSize: 12 }
                        }
                        Label {
                            text: screen.display(modelData.stateLabel, "Unknown")
                            color: screen.stateColor(text)
                            font.family: Theme.fontFamily
                            font.pixelSize: 12
                            font.weight: Font.DemiBold
                            wrapMode: Text.WordWrap
                            Layout.maximumWidth: 110
                        }
                    }
                    SettingsText { text: screen.display(modelData.probeLabel, "Worker probe —"); color: Theme.text }
                    SettingsText { text: screen.display(modelData.detail, "No provider detail reported."); font.pixelSize: 12 }
                    SettingsText { text: screen.display(modelData.lastRequestLabel, "Last request —"); font.pixelSize: 12 }
                }
            }
            SettingsCard {
                visible: !screen.visibleProfiles.length
                SettingsHeading { text: "Provider status is not available yet"; font.pixelSize: 16 }
                SettingsText { text: "Refresh the gateway to read its capabilities. Unreported providers and timings remain unknown." }
            }
            SettingsCard {
                SettingsHeading { text: "Route attempts"; font.pixelSize: 16 }
                SettingsText { text: page.value("routeAttempts", "Attempt, inference and total timings appear after a completed request.") }
            }
        }
        ColumnLayout {
            Layout.fillWidth: true
            Layout.preferredWidth: 310
            Layout.alignment: Qt.AlignTop
            spacing: 14
            SettingsCard {
                SettingsHeading { text: "Microphone"; font.pixelSize: 16 }
                SettingsText { text: page.value("microphone", "System default"); color: Theme.text }
                SettingsProgress { value: page.value("micLevel", 0); Accessible.name: "Microphone level" }
                SettingsText { visible: page.value("microphoneDbfs", false); text: page.value("micLevelLabel", "— dBFS"); font.pixelSize: 12 }
                SettingsText { text: page.value("microphoneStatus", "Level is shown while the microphone is active."); font.pixelSize: 12 }
            }
            SettingsCard {
                SettingsHeading { text: "Last result"; font.pixelSize: 16 }
                SettingsText { text: page.value("lastResult", "No result in this session.") }
                GlassButton { text: "Copy last result"; enabled: page.value("lastTextAvailable", false); onClicked: page.backend.action("copyLast") }
            }
            SettingsCard {
                SettingsHeading { text: "Corrections"; font.pixelSize: 16 }
                SettingsText { text: page.value("correctionsStatus", "Personal word rules live at your configured gateway.") }
                GlassButton { text: "Manage rules  →"; onClicked: page.backend.action("openCorrections") }
            }
            SettingsCard {
                SettingsHeading { text: "Your preferences"; font.pixelSize: 16 }
                SettingsText { text: "Languages · " + (page.value("outputLanguages", []).length ? page.value("outputLanguages", []).join(", ") : "Automatic") }
                SettingsText { text: "Audio cues · " + (page.value("audioCuesEnabled", true) ? page.value("audioCueVolume", 30) + "%" : "Muted") }
                GlassButton { text: "Edit preferences  →"; onClicked: page.backend.action("openTranscription") }
            }
            SettingsCard {
                SettingsHeading { text: "Updates · " + page.value("version", ""); font.pixelSize: 16 }
                SettingsText { text: page.value("updateStatus", "No update check yet.") }
                GlassButton { text: "Check for updates"; enabled: !page.value("updateBusy", false); onClicked: page.backend.action("checkUpdates") }
            }
        }
    }
}
