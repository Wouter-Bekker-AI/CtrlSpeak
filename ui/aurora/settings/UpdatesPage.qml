import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "../components"

SettingsScroll {
    id: screen
    required property var page
    readonly property bool busy: page.value("updateBusy", false)
    SettingsCard {
        padding: 26
        RowLayout {
            Layout.fillWidth: true
            Rectangle {
                implicitWidth: 56; implicitHeight: 56; radius: 18
                color: "#E3EBFF"
                border.color: "#CAD9FF"
                Label { anchors.centerIn: parent; text: "↓"; color: Theme.accent; font.pixelSize: 32 }
            }
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 4
                SettingsHeading { text: "Software updates"; font.pixelSize: 23 }
                SettingsText { text: "CtrlSpeak " + page.value("version", "") + " · stable channel" }
            }
        }
        Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: "#D7DFF0" }
        SettingsHeading { objectName: "updateStatusLabel"; text: page.value("updateStatus", "Ready to check for updates."); font.pixelSize: 19 }
        SettingsText { text: page.value("updateLastCheck", "No update check yet.") }
        SettingsText { text: page.value("updateTransfer", ""); visible: !!text }
        SettingsProgress { objectName: "updateProgressBar"; value: page.value("updateProgress", 0); Accessible.name: "Update download progress" }
        SettingsText {
            text: page.value("updateProgressText", page.value("updateProgress", 0) > 0 ? Math.round(page.value("updateProgress", 0)) + "% downloaded" : "")
            visible: !!text
            font.pixelSize: 12
        }
        Flow {
            Layout.fillWidth: true
            spacing: 10
            GlassButton {
                objectName: "checkUpdatesButton"
                text: screen.busy ? "Working…" : "Check for updates"
                primary: !page.value("updateCanDownload", false) && !page.value("updateCanInstall", false)
                enabled: page.value("updateCanCheck", !screen.busy)
                onClicked: page.backend.action("checkUpdates")
            }
            GlassButton {
                objectName: "downloadUpdateButton"
                text: "Download update"
                primary: page.value("updateCanDownload", false)
                enabled: page.value("updateCanDownload", false)
                onClicked: page.backend.action("downloadUpdate")
            }
            GlassButton {
                objectName: "installUpdateButton"
                text: page.value("updateRestoring", false) ? "Restart with 0.9.0" : "Install and restart"
                primary: true
                visible: page.value("updateCanInstall", false)
                enabled: page.value("updateCanInstall", false) && !screen.busy
                onClicked: page.backend.action("installUpdate")
            }
            GlassButton {
                objectName: "cancelUpdateButton"
                text: "Cancel"
                visible: page.value("updateCanCancel", false)
                enabled: page.value("updateCanCancel", false)
                onClicked: page.backend.action("cancelUpdate")
            }
        }
        Flow {
            Layout.fillWidth: true
            spacing: 10
            GlassButton {
                text: "View release  ↗"
                enabled: page.value("updateReleaseAvailable", false)
                onClicked: page.backend.action("viewRelease")
            }
            GlassButton { text: "Copy diagnostics"; onClicked: page.backend.action("copyUpdateDiagnostics") }
            GlassButton {
                objectName: "restore090Button"
                text: "Roll back to 0.9.0"
                visible: page.value("updateCanRestore", false)
                onClicked: page.backend.action("restore090")
            }
        }
    }
    SettingsCard {
        SettingsHeading { text: "The same trusted update path"; font.pixelSize: 17 }
        SettingsText { text: "Updates are signed and verified before installation. If a new version cannot start, CtrlSpeak restores the previous working executable." }
        SettingsText {
            text: page.value("updateRuntime", "")
            visible: !!text
            color: Theme.text
        }
        GlassCheck {
            text: "Show What’s New after an update"
            checked: page.value("showWhatsNew", true)
            Layout.fillWidth: true
            onToggled: page.backend.savePreferences({showWhatsNew: checked})
        }
    }
    SettingsCard {
        visible: !!page.value("updateNotes", "")
        SettingsHeading { text: page.value("updateVersion", "") ? "What’s new in " + page.value("updateVersion", "") : "Release notes"; font.pixelSize: 17 }
        SettingsText { text: page.value("updateNotes", ""); color: Theme.text }
    }
}
