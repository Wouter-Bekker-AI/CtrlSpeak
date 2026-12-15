import QtQuick
import QtQuick.Layouts
import "settings"

Item {
    id: settingsRoot
    required property string pageName
    required property var backend
    readonly property var state: backend ? backend.state : ({})

    function value(name, fallback) {
        return state && state[name] !== undefined && state[name] !== null ? state[name] : fallback
    }
    function optionIndex(options, key, selected) {
        for (let i = 0; i < options.length; ++i)
            if ((key ? options[i][key] : options[i]) === selected) return i
        return -1
    }
    ColumnLayout {
        anchors.fill: parent
        spacing: 10
        Loader {
            Layout.fillWidth: true
            Layout.fillHeight: true
            sourceComponent: {
                switch (settingsRoot.pageName.toLowerCase()) {
                case "transcription": return transcription
                case "routing": return routing
                case "corrections": return corrections
                case "updates": return updates
                case "system": return system
                default: return transcription
                }
            }
        }
        SettingsText {
            objectName: "settingsStatusLabel"
            text: settingsRoot.value("preferencesStatus", "")
            visible: !!text
            Layout.rightMargin: 12
            Accessible.name: text
        }
    }
    Component { id: transcription; TranscriptionPage { page: settingsRoot } }
    Component { id: routing; RoutingPage { page: settingsRoot } }
    Component { id: corrections; CorrectionsPage { page: settingsRoot } }
    Component { id: updates; UpdatesPage { page: settingsRoot } }
    Component { id: system; SystemPage { page: settingsRoot } }
}
