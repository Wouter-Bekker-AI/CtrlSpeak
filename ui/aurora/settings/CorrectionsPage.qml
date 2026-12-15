import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "../components"

SettingsScroll {
    id: screen
    required property var page
    property string selectedId: ""
    property bool selectedEnabled: true
    property string selectedScope: "user"
    property string validation: ""
    readonly property bool busy: page.value("correctionsBusy", false)
    readonly property bool remote: page.value("correctionsAvailable", page.value("backend", "bundled") === "api")
    readonly property var rules: page.value("corrections", [])
    Component.onCompleted: if (screen.remote) page.backend.action("refreshCorrections")
    function clearEditor() {
        selectedId = ""; sourceField.clear(); replacementField.clear()
        selectedScope = "user"; selectedEnabled = true; validation = ""
    }
    function selectRule(rule) {
        selectedId = String(rule.id)
        sourceField.text = String(rule.source_phrase || "")
        replacementField.text = String(rule.replacement_phrase || "")
        selectedScope = rule.scope || "user"
        selectedEnabled = !!rule.enabled
        validation = ""
    }
    function saveRule() {
        const source = sourceField.text.trim()
        const replacement = replacementField.text.trim()
        if (!source || !replacement || source === replacement) {
            validation = "Enter two different, non-empty phrases."
            return
        }
        validation = ""
        const fields = {source_phrase: source, replacement_phrase: replacement, scope: selectedScope}
        if (selectedId) fields.id = selectedId
        page.backend.correction(selectedId ? "update" : "add", fields)
    }
    SettingsCard {
        SettingsHeading { text: "Teach CtrlSpeak your vocabulary" }
        SettingsText { text: "Turn names, specialist terms and frequently misheard phrases into the words you mean." }
        SettingsText { text: page.value("correctionsGatewayLabel", ""); visible: !!text; color: Theme.text; font.pixelSize: 12 }
        SettingsText {
            visible: !screen.remote
            text: "Select Remote API in Transcription to manage gateway corrections. Rules are stored on the configured gateway."
            color: Theme.warning
        }
        GridLayout {
            Layout.fillWidth: true
            columns: screen.width > 670 ? 2 : 1
            columnSpacing: 16
            rowSpacing: 10
            ColumnLayout {
                Layout.fillWidth: true
                SettingsText { text: "WHEN CTRLSPEAK HEARS"; font.pixelSize: 11; font.letterSpacing: 1.1 }
                SettingsField { id: sourceField; objectName: "correctionSourceField"; placeholderText: "The phrase to recognise"; fieldLabel: "When CtrlSpeak hears"; enabled: screen.remote && !screen.busy }
            }
            ColumnLayout {
                Layout.fillWidth: true
                SettingsText { text: "REPLACE WITH"; font.pixelSize: 11; font.letterSpacing: 1.1 }
                SettingsField { id: replacementField; objectName: "correctionReplacementField"; placeholderText: "Your preferred wording"; fieldLabel: "Replacement phrase"; enabled: screen.remote && !screen.busy; onAccepted: screen.saveRule() }
            }
        }
        GridLayout {
            Layout.fillWidth: true
            columns: screen.width > 670 ? 2 : 1
            columnSpacing: 16
            SettingsCombo {
                fieldLabel: "Correction scope"
                model: [{id: "user", label: "Just me · user scope"}, {id: "global", label: "All users · administrator only"}]
                textRole: "label"
                enabled: screen.remote && !screen.busy && !screen.selectedId
                currentIndex: page.optionIndex(model, "id", screen.selectedScope)
                onActivated: screen.selectedScope = model[currentIndex].id
            }
            RowLayout {
                GlassButton {
                    objectName: "saveCorrectionButton"
                    text: screen.selectedId ? "Save selected rule" : "Add correction"
                    primary: true
                    enabled: screen.remote && !screen.busy
                    onClicked: screen.saveRule()
                }
                GlassButton { text: "Clear"; onClicked: screen.clearEditor() }
            }
        }
        SettingsText { visible: !!screen.validation; text: screen.validation; color: Theme.error }
        SettingsText { visible: screen.selectedScope === "global"; text: "Global rules affect every gateway user and require administrator permission."; color: Theme.warning }
    }
    SettingsCard {
        RowLayout {
            Layout.fillWidth: true
            SettingsHeading { text: "Known-word rules" }
            GlassButton { text: screen.busy ? "Working…" : "Refresh"; enabled: screen.remote && !screen.busy; onClicked: page.backend.action("refreshCorrections") }
        }
        SettingsField { id: search; objectName: "correctionSearchField"; placeholderText: "Search heard or replacement text…"; fieldLabel: "Search corrections" }
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 7
            Repeater {
                id: ruleRepeater
                model: screen.rules.filter(function(rule) {
                    return !search.text || (String(rule.source_phrase) + " " + String(rule.replacement_phrase)).toLowerCase().indexOf(search.text.toLowerCase()) >= 0
                })
                delegate: ItemDelegate {
                    required property var modelData
                    objectName: "correctionRule-" + modelData.id
                    Layout.fillWidth: true
                    implicitHeight: ruleContents.implicitHeight + 26
                    activeFocusOnTab: true
                    Accessible.name: String(modelData.source_phrase) + " replaced with " + String(modelData.replacement_phrase) + ", " + (modelData.enabled ? "enabled" : "disabled")
                    onClicked: screen.selectRule(modelData)
                    background: Rectangle {
                        radius: 12
                        color: String(modelData.id) === screen.selectedId ? "#DCE7FF" : (parent.hovered ? "#E9EEFC" : "#77FFFFFF")
                        border.color: parent.activeFocus ? Theme.accent : (String(modelData.id) === screen.selectedId ? "#A9C3FF" : "#D6DFF1")
                        border.width: parent.activeFocus ? 2 : 1
                    }
                    contentItem: ColumnLayout {
                        id: ruleContents
                        spacing: 5
                        RowLayout {
                            Layout.fillWidth: true
                            SettingsText { text: String(modelData.source_phrase || ""); color: Theme.text; font.weight: Font.DemiBold }
                            Label { text: "→"; color: Theme.accent; font.pixelSize: 16 }
                            SettingsText { text: String(modelData.replacement_phrase || ""); color: Theme.text }
                        }
                        SettingsText { text: (modelData.scope || "user") + " scope · " + (modelData.enabled ? "Enabled" : "Disabled") + " · Priority " + (modelData.priority || 0); font.pixelSize: 11 }
                    }
                }
            }
            SettingsText {
                visible: ruleRepeater.count === 0
                text: screen.busy ? "Loading your corrections…" : (search.text ? "No rules match this search." : "No corrections loaded. Add a phrase above, or refresh the gateway.")
            }
        }
        Flow {
            Layout.fillWidth: true
            spacing: 10
            GlassButton {
                text: screen.selectedEnabled ? "Disable selected" : "Enable selected"
                enabled: !!screen.selectedId && !screen.busy && screen.remote
                onClicked: page.backend.correction("update", {id: screen.selectedId, enabled: !screen.selectedEnabled})
            }
            GlassButton {
                objectName: "deleteCorrectionButton"
                text: "Delete selected"
                danger: true
                enabled: !!screen.selectedId && !screen.busy && screen.remote
                onClicked: page.backend.correction("delete", {id: screen.selectedId})
            }
        }
        SettingsText { text: page.value("correctionsStatus", "Corrections have not been loaded.") }
    }
    Connections {
        target: page.backend
        function onStateChanged() {
            if (!screen.selectedId) return
            const rule = screen.rules.find(function(item) { return String(item.id) === screen.selectedId })
            if (rule) screen.selectedEnabled = !!rule.enabled
            else if (!screen.busy) screen.clearEditor()
        }
    }
}
