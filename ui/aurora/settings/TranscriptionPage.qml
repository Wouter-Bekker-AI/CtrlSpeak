import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "../components"

SettingsScroll {
    id: screen
    required property var page
    property string selectedBackend: page.value("backend", "bundled")
    property string selectedStrategy: page.value("providerStrategy", "server-default")
    property bool cleanup: page.value("gpuCleanupEnabled", false)
    property bool formatting: page.value("gpuCleanupPreserveFormatting", false)
    property string feedback: page.value("feedbackCaptureMethod", "active_field_on_enter")
    property var languages: page.value("outputLanguages", [])
    property string validation: ""
    readonly property var strategies: page.value("strategyChoices", [])
    readonly property var allLanguages: page.value("languageChoices", [])

    function toggleLanguage(code) {
        let selected = languages.slice()
        const index = selected.indexOf(code)
        if (index >= 0) selected.splice(index, 1)
        else if (selected.length < 5) selected.push(code)
        else { validation = "Choose up to five languages, or use Automatic."; return }
        validation = ""
        languages = selected
    }
    function save() {
        page.backend.saveBackend({backend: selectedBackend, providerStrategy: selectedStrategy,
            gpuCleanupEnabled: cleanup, gpuCleanupPreserveFormatting: formatting,
            outputLanguages: languages, feedbackCaptureMethod: feedback})
    }

    SettingsCard {
        RowLayout {
            Layout.fillWidth: true
            SettingsHeading { text: "Make every word yours" }
            GlassButton { objectName: "saveTranscriptionButton"; text: "Save preferences"; primary: true; onClicked: screen.save() }
        }
        SettingsText { text: "Choose how CtrlSpeak transcribes, then shape the text it returns." }
        GridLayout {
            Layout.fillWidth: true
            columns: screen.width > 650 ? 2 : 1
            columnSpacing: 18
            rowSpacing: 12
            ColumnLayout {
                Layout.fillWidth: true
                SettingsText { text: "TRANSCRIPTION ENGINE"; font.pixelSize: 11; font.letterSpacing: 1.1 }
                SettingsCombo {
                    objectName: "backendSelector"
                    fieldLabel: "Transcription engine"
                    model: [{id: "bundled", label: "Embedded / local"}, {id: "api", label: "Remote API"}]
                    textRole: "label"
                    currentIndex: page.optionIndex(model, "id", screen.selectedBackend)
                    onActivated: screen.selectedBackend = model[currentIndex].id
                }
            }
            ColumnLayout {
                Layout.fillWidth: true
                SettingsText { text: "PROVIDER ROUTE"; font.pixelSize: 11; font.letterSpacing: 1.1 }
                SettingsCombo {
                    objectName: "transcriptionRouteSelector"
                    fieldLabel: "Provider route"
                    model: screen.strategies
                    textRole: "label"
                    enabled: screen.selectedBackend === "api"
                    currentIndex: page.optionIndex(model, "id", screen.selectedStrategy)
                    onActivated: screen.selectedStrategy = model[currentIndex].id
                }
            }
        }
        Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: "#D7DFF0" }
        GlassCheck {
            text: "Use S1 Mini cleanup on the Ubuntu GPU"
            checked: screen.cleanup
            onToggled: screen.cleanup = checked
            Layout.fillWidth: true
        }
        SettingsText { text: "English GPU transcripts only. OpenAI, Tiny and unavailable cleanup return ordinary corrected text. Save and restart to apply engine and cleanup changes." }
        GlassCheck {
            visible: screen.cleanup
            text: "Preserve paragraphs and line breaks"
            checked: screen.formatting
            onToggled: screen.formatting = checked
            Layout.fillWidth: true
        }
        SettingsText {
            visible: screen.cleanup
            text: "Off keeps one safe line for AnyDesk and terminals. On keeps document paragraphs; a line break can submit a terminal command. Tabs and command controls are always blocked. Formatting applies after Save."
        }
    }

    GridLayout {
        Layout.fillWidth: true
        columns: screen.width > 760 ? 2 : 1
        columnSpacing: 16
        rowSpacing: 16
        SettingsCard {
            Layout.alignment: Qt.AlignTop
            SettingsHeading { text: "Output languages" }
            SettingsText { text: "Automatic detects any language. Select one to force it, or up to five to allow." }
            RowLayout {
                Layout.fillWidth: true
                GlassButton {
                    text: "Automatic"
                    primary: screen.languages.length === 0
                    onClicked: { screen.languages = []; screen.validation = "" }
                }
                GlassButton {
                    text: "English only"
                    onClicked: { screen.languages = ["en"]; screen.validation = "" }
                }
            }
            SettingsField { id: languageSearch; placeholderText: "Find a language…"; fieldLabel: "Search languages" }
            ListView {
                id: languageList
                Layout.fillWidth: true
                Layout.preferredHeight: 228
                clip: true
                spacing: 1
                boundsBehavior: Flickable.StopAtBounds
                model: screen.allLanguages.filter(function(item) {
                    return !languageSearch.text || (item.label + " " + item.code).toLowerCase().indexOf(languageSearch.text.toLowerCase()) >= 0
                })
                ScrollBar.vertical: ScrollBar { }
                delegate: GlassCheck {
                    required property var modelData
                    width: ListView.view.width - 14
                    text: modelData.label + "  (" + modelData.code + ")"
                    checked: screen.languages.indexOf(modelData.code) >= 0
                    enabled: screen.languages.length < 5 || screen.languages.indexOf(modelData.code) >= 0
                    onToggled: screen.toggleLanguage(modelData.code)
                }
            }
            SettingsText {
                text: screen.validation || (screen.languages.length ? screen.languages.length + " of 5 selected · " + screen.languages.join(", ") : "Automatic language detection")
                color: screen.validation ? Theme.error : Theme.muted
            }
        }
        SettingsCard {
            Layout.alignment: Qt.AlignTop
            SettingsHeading { text: "Text & corrections" }
            SettingsText { text: "AUTOMATIC EDIT FEEDBACK"; font.pixelSize: 11; font.letterSpacing: 1.1 }
            SettingsCombo {
                objectName: "feedbackSelector"
                fieldLabel: "Automatic edit feedback"
                model: [{id: "active_field_on_enter", label: "Capture confirmed edits on Enter"}, {id: "disabled", label: "Disabled"}]
                textRole: "label"
                currentIndex: page.optionIndex(model, "id", screen.feedback)
                onActivated: screen.feedback = model[currentIndex].id
            }
            SettingsText { text: "Bare Enter can submit confirmed edits. A bounded local dictation audit retains raw, cleaned and insertion text, up to about 6 MiB. Keep those logs private." }
            GlassButton { text: "Manage corrections  →"; onClicked: page.backend.action("openCorrections") }
            Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: "#D7DFF0" }
            SettingsHeading { text: "Your connection"; font.pixelSize: 15 }
            SettingsText { text: "Gateway URL and credentials are managed in System. Saved connection changes take effect after restart." }
            GlassButton { text: "Connection settings  →"; onClicked: page.backend.action("openSystem") }
        }
    }
    SettingsCard {
        padding: 18
        RowLayout {
            Layout.fillWidth: true
            SettingsText { text: page.value("backendStatus", "Your current preferences are ready to edit.") }
            GlassButton { text: "Save preferences"; primary: true; onClicked: screen.save() }
        }
    }
}
