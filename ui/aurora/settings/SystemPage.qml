import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "../components"

SettingsScroll {
    id: screen
    required property var page
    property string selectedMicrophone: page.value("microphone", "System default")
    property string selectedDevice: page.value("cudaSupported", false) ? page.value("device", "cpu") : "cpu"
    property string selectedModel: page.value("model", "small")
    property string gatewayUrl: page.value("apiUrl", "")
    property string primaryKey: page.value("primaryKeyId", "ctrl_r")
    property string secondaryKey: page.value("secondaryKeyId", "ctrl_l")
    property bool rememberKey: false
    property string connectionNotice: ""
    function saveConnection() {
        const fields = {apiUrl: gatewayUrl}
        // Secret values are write-only. Empty untouched fields preserve existing credentials.
        if (tokenField.text.length) fields.apiToken = tokenField.text
        if (keyField.text.length) {
            fields.openaiApiKey = keyField.text
            fields.rememberOpenaiKey = rememberKey
        }
        page.backend.saveBackend(fields)
        tokenField.clear()
        keyField.clear()
        connectionNotice = "Credential entry fields cleared. See the connection status below for the save result."
    }
    Component.onDestruction: { tokenField.clear(); keyField.clear() }

    GridLayout {
        Layout.fillWidth: true
        columns: screen.width > 800 ? 2 : 1
        columnSpacing: 16
        rowSpacing: 16
        SettingsCard {
            Layout.alignment: Qt.AlignTop
            SettingsHeading { text: "Audio & local engine" }
            SettingsText { text: "INPUT MICROPHONE"; font.pixelSize: 11; font.letterSpacing: 1.1 }
            SettingsCombo {
                objectName: "microphoneSelector"
                fieldLabel: "Input microphone"
                model: page.value("microphones", ["System default"])
                currentIndex: page.optionIndex(model, "", screen.selectedMicrophone)
                onActivated: screen.selectedMicrophone = model[currentIndex]
            }
            Flow {
                Layout.fillWidth: true
                    spacing: 8
                GlassButton { text: "Apply input"; onClicked: page.backend.saveSystem({microphone: screen.selectedMicrophone}) }
                GlassButton { text: "Refresh list"; onClicked: page.backend.action("refreshMicrophones") }
            }
            SettingsText { text: page.value("microphoneStatus", "System default is used unless a microphone is selected."); font.pixelSize: 12 }
            SettingsProgress { value: page.value("micLevel", 0); Accessible.name: "Microphone level" }
            SettingsText { visible: page.value("microphoneDbfs", false); text: page.value("micLevelLabel", "— dBFS"); font.pixelSize: 12 }
            GlassCheck {
                text: "Show microphone level in dBFS"
                checked: page.value("microphoneDbfs", false)
                Layout.fillWidth: true
                onToggled: page.backend.savePreferences({microphoneDbfs: checked})
            }
            Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: "#D7DFF0" }
            SettingsText { text: "EMBEDDED DEVICE"; font.pixelSize: 11; font.letterSpacing: 1.1 }
            SettingsCombo {
                objectName: "embeddedDeviceSelector"
                fieldLabel: "Embedded device"
                model: page.value("cudaSupported", false) ? [{id: "cpu", label: "CPU"}, {id: "cuda", label: "CUDA GPU"}] : [{id: "cpu", label: "CPU"}]
                textRole: "label"
                currentIndex: Math.max(0, page.optionIndex(model, "id", screen.selectedDevice))
                onActivated: screen.selectedDevice = model[currentIndex].id
            }
            Flow {
                Layout.fillWidth: true
                    spacing: 8
                GlassButton { text: "Apply device"; enabled: !page.value("systemBusy", false) && !page.value("captureBusy", false); onClicked: page.backend.saveSystem({device: screen.selectedDevice}) }
                GlassButton {
                    text: page.value("cudaInstallSupported", false) ? "Prepare CUDA" : "Recheck CUDA"
                    visible: page.value("cudaSupported", false)
                    enabled: !page.value("systemBusy", false) && !page.value("captureBusy", false)
                    onClicked: page.backend.action("installCuda")
                }
            }
            SettingsText { text: page.value("cudaStatus", "CUDA status has not been checked."); font.pixelSize: 12 }
            Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: "#D7DFF0" }
            SettingsText { text: "EMBEDDED MODEL"; font.pixelSize: 11; font.letterSpacing: 1.1 }
            SettingsCombo {
                objectName: "embeddedModelSelector"
                fieldLabel: "Embedded model"
                model: ["small", "large-v3"]
                currentIndex: page.optionIndex(model, "", screen.selectedModel)
                onActivated: screen.selectedModel = model[currentIndex]
            }
            RowLayout {
                GlassButton { text: "Activate model"; enabled: !page.value("systemBusy", false) && !page.value("captureBusy", false); onClicked: page.backend.saveSystem({model: screen.selectedModel}) }
                GlassButton { text: "Download"; enabled: !page.value("systemBusy", false) && !page.value("captureBusy", false); onClicked: page.backend.saveSystem({downloadModel: screen.selectedModel}) }
            }
            SettingsText { text: "Current model · " + page.value("modelStatus", page.value("model", "small")); font.pixelSize: 12 }
            SettingsText { visible: page.value("systemBusy", false); text: "Preparing the local runtime…"; color: Theme.accent; font.pixelSize: 12 }
        }
        SettingsCard {
            Layout.alignment: Qt.AlignTop
            SettingsHeading { text: "Connection & credentials" }
            SettingsText { text: "GATEWAY URL"; font.pixelSize: 11; font.letterSpacing: 1.1 }
            SettingsField {
                objectName: "gatewayUrlField"
                fieldLabel: "Gateway URL"
                placeholderText: "https://your-gateway.example"
                text: screen.gatewayUrl
                onTextEdited: screen.gatewayUrl = text
                inputMethodHints: Qt.ImhUrlCharactersOnly
            }
            SettingsText { text: "GATEWAY BEARER TOKEN"; font.pixelSize: 11; font.letterSpacing: 1.1 }
            SettingsField {
                id: tokenField
                objectName: "gatewayTokenField"
                fieldLabel: "Gateway bearer token"
                placeholderText: page.value("apiTokenPresent", false) ? "Token configured · enter to replace" : "Enter a gateway token"
                echoMode: TextInput.Password
                inputMethodHints: Qt.ImhHiddenText | Qt.ImhNoPredictiveText | Qt.ImhSensitiveData
            }
            SettingsText { text: "OPENAI API KEY"; font.pixelSize: 11; font.letterSpacing: 1.1 }
            SettingsField {
                id: keyField
                objectName: "openaiKeyField"
                fieldLabel: "OpenAI API key"
                placeholderText: page.value("openaiKeyPresent", false) ? "Key configured · enter to replace" : "Enter an OpenAI key"
                echoMode: TextInput.Password
                inputMethodHints: Qt.ImhHiddenText | Qt.ImhNoPredictiveText | Qt.ImhSensitiveData
            }
            GlassCheck {
                text: "Remember securely on this computer"
                checked: screen.rememberKey
                enabled: page.value("secureStorageAvailable", false)
                onToggled: screen.rememberKey = checked
                Layout.fillWidth: true
            }
            SettingsText {
                text: page.value("secureStorageAvailable", false) ? "Your OpenAI key can be stored in the Windows credential vault. Leaving a secret field blank keeps its existing value." : "OpenAI keys are session-only on this platform. Leaving a secret field blank keeps its existing value."
                font.pixelSize: 12
            }
            Flow {
                Layout.fillWidth: true
                    spacing: 8
                GlassButton { objectName: "saveConnectionButton"; text: "Save connection"; primary: true; onClicked: screen.saveConnection() }
                GlassButton { text: "Forget OpenAI key"; enabled: page.value("openaiKeyPresent", false); onClicked: { keyField.clear(); page.backend.action("forgetOpenaiKey") } }
                GlassButton { text: "Clear gateway token"; enabled: page.value("apiTokenPresent", false); onClicked: { tokenField.clear(); page.backend.action("clearGatewayToken") } }
            }
            SettingsText { text: "Restart CtrlSpeak to apply saved backend and connection changes."; color: Theme.text; font.pixelSize: 12 }
            SettingsText { visible: !!screen.connectionNotice; text: screen.connectionNotice; font.pixelSize: 12 }
            SettingsText { text: page.value("backendStatus", ""); visible: !!text; font.pixelSize: 12 }
        }
    }
    SettingsCard {
        SettingsHeading { text: "Capture preferences" }
        SettingsText { text: "Keep your familiar gestures, with keys that suit the way you work. Hold the primary key for Hold to Talk; the paired gestures for Hands-free and Live are shown in Guide." }
        GridLayout {
            Layout.fillWidth: true
            columns: screen.width > 650 ? 2 : 1
            columnSpacing: 18
            rowSpacing: 12
            ColumnLayout {
                Layout.fillWidth: true
                SettingsText { text: "PRIMARY KEY"; font.pixelSize: 11; font.letterSpacing: 1.1 }
                SettingsCombo {
                    objectName: "primaryKeySelector"
                    fieldLabel: "Primary dictation key"
                    model: page.value("keyChoices", [])
                    textRole: "label"
                    currentIndex: page.optionIndex(model, "id", screen.primaryKey)
                    onActivated: screen.primaryKey = model[currentIndex].id
                }
            }
            ColumnLayout {
                Layout.fillWidth: true
                SettingsText { text: "SECONDARY KEY"; font.pixelSize: 11; font.letterSpacing: 1.1 }
                SettingsCombo {
                    objectName: "secondaryKeySelector"
                    fieldLabel: "Secondary dictation key"
                    model: page.value("keyChoices", [])
                    textRole: "label"
                    currentIndex: page.optionIndex(model, "id", screen.secondaryKey)
                    onActivated: screen.secondaryKey = model[currentIndex].id
                }
            }
        }
        SettingsText { visible: screen.primaryKey === screen.secondaryKey; text: "Choose two different keys for the dictation gestures."; color: Theme.warning }
        GlassButton {
            objectName: "saveShortcutButton"
            text: "Save shortcut keys"
            enabled: screen.primaryKey !== screen.secondaryKey && !page.value("captureBusy", false)
            onClicked: page.backend.savePreferences({primaryKeyId: screen.primaryKey, secondaryKeyId: screen.secondaryKey})
        }
        Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: "#D7DFF0" }
        GlassCheck {
            objectName: "liveOptInCheck"
            text: "Enable Live Dictation"
            checked: page.value("liveEnabled", false)
            enabled: page.value("liveSupported", false) && !page.value("captureBusy", false)
            Layout.fillWidth: true
            onToggled: page.backend.savePreferences({liveEnabled: checked})
        }
        SettingsText {
            text: page.value("liveSupported", false) ? "Live inserts stable phrases as you speak. Enabling it asks for confirmation before it becomes available; your provider route can use paid API requests." : "Live Dictation requires Windows physical-input safeguards. Hold to Talk and Hands-free remain available on X11 desktops."
            font.pixelSize: 12
        }
    }
    SettingsCard {
        SettingsHeading { text: "Runtime controls" }
        SettingsText { text: page.value("systemStatus", "Client and discovery status will appear here.") }
        Flow {
            Layout.fillWidth: true
            spacing: 10
            GlassButton { objectName: "startClientButton"; text: "Start client"; enabled: !page.value("clientEnabled", false); onClicked: page.backend.action("startClient") }
            GlassButton { objectName: "stopClientButton"; text: "Stop client"; enabled: page.value("clientEnabled", false); onClicked: page.backend.action("stopClient") }
            GlassButton { text: "Refresh servers"; onClicked: page.backend.action("refreshServers") }
            GlassButton { text: "Open logs folder  ↗"; onClicked: page.backend.action("openLogs") }
        }
        Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: "#D7DFF0" }
        Flow {
            Layout.fillWidth: true
            spacing: 10
            GlassButton { text: "Hide to tray"; onClicked: page.backend.action("hide") }
            GlassButton { text: "Quit CtrlSpeak"; danger: true; onClicked: page.backend.action("quit") }
        }
    }
}
