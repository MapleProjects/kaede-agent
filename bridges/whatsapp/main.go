package main

import (
	"bufio"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"net"
	"os"
	"os/signal"
	"path/filepath"
	"sync"
	"syscall"

	"github.com/mdp/qrterminal/v3"
	"go.mau.fi/whatsmeow"
	"go.mau.fi/whatsmeow/proto/waE2E"
	"go.mau.fi/whatsmeow/store/sqlstore"
	"go.mau.fi/whatsmeow/types"
	"go.mau.fi/whatsmeow/types/events"
	waLog "go.mau.fi/whatsmeow/util/log"
	"google.golang.org/protobuf/proto"
	_ "modernc.org/sqlite"
)

type OutgoingCmd struct {
	Type    string `json:"type"`
	JID     string `json:"jid"`
	Text    string `json:"text"`
	Path    string `json:"path"`
	Kind    string `json:"kind"`
	Caption string `json:"caption"`
}

func main() {
	sockPath := flag.String("socket", "", "Unix domain socket path for IPC")
	dbPath := flag.String("db", "whatsmeow.db", "SQLite store path")
	mediaDir := flag.String("media-dir", os.TempDir(), "Directory for downloaded inbound media")
	pairMode := flag.Bool("pair", false, "Run interactive QR pairing in terminal and exit once connected")
	flag.Parse()

	if err := os.MkdirAll(filepath.Dir(*dbPath), 0o700); err != nil {
		fmt.Fprintf(os.Stderr, "mkdir db: %v\n", err)
		os.Exit(1)
	}
	if err := os.MkdirAll(*mediaDir, 0o700); err != nil {
		fmt.Fprintf(os.Stderr, "mkdir media: %v\n", err)
		os.Exit(1)
	}

	ctx := context.Background()
	dsn := fmt.Sprintf("file:%s?_pragma=foreign_keys(1)&_pragma=journal_mode(WAL)", *dbPath)
	container, err := sqlstore.New(ctx, "sqlite", dsn, waLog.Noop)
	if err != nil {
		fmt.Fprintf(os.Stderr, "sqlstore: %v\n", err)
		os.Exit(1)
	}
	deviceStore, err := container.GetFirstDevice(ctx)
	if err != nil {
		fmt.Fprintf(os.Stderr, "device: %v\n", err)
		os.Exit(1)
	}

	client := whatsmeow.NewClient(deviceStore, waLog.Noop)

	var (
		mu      sync.Mutex
		clients = make(map[net.Conn]struct{})
	)
	broadcast := func(v any) {
		raw, err := json.Marshal(v)
		if err != nil {
			return
		}
		raw = append(raw, '\n')
		mu.Lock()
		defer mu.Unlock()
		for c := range clients {
			if _, err := c.Write(raw); err != nil {
				_ = c.Close()
				delete(clients, c)
			}
		}
	}

	pairedDone := make(chan struct{})
	client.AddEventHandler(func(evt any) {
		switch v := evt.(type) {
		case *events.Connected:
			broadcast(map[string]any{"type": "connected"})
			if *pairMode {
				fmt.Println("WhatsApp paired and connected.")
				select {
				case <-pairedDone:
				default:
					close(pairedDone)
				}
			}
		case *events.Message:
			if v.Info.IsFromMe {
				return
			}
			jid := v.Info.Chat.String()
			text := ""
			imagePath := ""
			if v.Message.Conversation != nil {
				text = *v.Message.Conversation
			} else if v.Message.ExtendedTextMessage != nil && v.Message.ExtendedTextMessage.Text != nil {
				text = *v.Message.ExtendedTextMessage.Text
			} else if v.Message.ImageMessage != nil {
				if v.Message.ImageMessage.Caption != nil {
					text = *v.Message.ImageMessage.Caption
				}
				if data, err := client.Download(context.Background(), v.Message.ImageMessage); err == nil {
					out := filepath.Join(*mediaDir, fmt.Sprintf("wa-%s.jpg", v.Info.ID))
					if os.WriteFile(out, data, 0o600) == nil {
						imagePath = out
					}
				}
			}
			if text == "" && imagePath == "" {
				return
			}
			broadcast(map[string]any{
				"type":       "message",
				"jid":        jid,
				"text":       text,
				"image_path": imagePath,
			})
		}
	})

	if client.Store.ID == nil {
		qrChan, _ := client.GetQRChannel(context.Background())
		if err := client.Connect(); err != nil {
			fmt.Fprintf(os.Stderr, "connect: %v\n", err)
			os.Exit(1)
		}
		if *pairMode {
			for evt := range qrChan {
				if evt.Event == "code" {
					qrterminal.GenerateHalfBlock(evt.Code, qrterminal.L, os.Stdout)
				} else if evt.Event == "success" {
					break
				}
			}
			<-pairedDone
			client.Disconnect()
			return
		}
		go func() {
			for evt := range qrChan {
				if evt.Event == "code" {
					broadcast(map[string]any{"type": "qr", "code": evt.Code})
				}
			}
		}()
	} else {
		if err := client.Connect(); err != nil {
			fmt.Fprintf(os.Stderr, "connect: %v\n", err)
			os.Exit(1)
		}
		if *pairMode {
			fmt.Println("Already paired with WhatsApp.")
			client.Disconnect()
			return
		}
	}

	if *sockPath == "" {
		fmt.Fprintln(os.Stderr, "--socket is required outside --pair mode")
		os.Exit(1)
	}
	_ = os.Remove(*sockPath)
	ln, err := net.Listen("unix", *sockPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "listen unix: %v\n", err)
		os.Exit(1)
	}

	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			mu.Lock()
			clients[conn] = struct{}{}
			mu.Unlock()
			go handleSocket(conn, client, &mu, clients)
		}
	}()

	sig := make(chan os.Signal, 1)
	signal.Notify(sig, os.Interrupt, syscall.SIGTERM)
	<-sig
	_ = ln.Close()
	client.Disconnect()
}

func handleSocket(conn net.Conn, client *whatsmeow.Client, mu *sync.Mutex, clients map[net.Conn]struct{}) {
	defer func() {
		mu.Lock()
		delete(clients, conn)
		mu.Unlock()
		_ = conn.Close()
	}()
	scanner := bufio.NewScanner(conn)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		var cmd OutgoingCmd
		if err := json.Unmarshal(scanner.Bytes(), &cmd); err != nil {
			continue
		}
		jid, err := types.ParseJID(cmd.JID)
		if err != nil {
			continue
		}
		ctx := context.Background()
		switch cmd.Type {
		case "typing":
			_ = client.SendChatPresence(ctx, jid, types.ChatPresenceComposing, types.ChatPresenceMediaText)
		case "send_text":
			_, _ = client.SendMessage(ctx, jid, &waE2E.Message{
				Conversation: proto.String(cmd.Text),
			})
		case "send_media":
			raw, err := os.ReadFile(cmd.Path)
			if err != nil {
				continue
			}
			if cmd.Kind == "photo" {
				up, err := client.Upload(ctx, raw, whatsmeow.MediaImage)
				if err != nil {
					continue
				}
				_, _ = client.SendMessage(ctx, jid, &waE2E.Message{
					ImageMessage: &waE2E.ImageMessage{
						Caption:       proto.String(cmd.Caption),
						URL:           proto.String(up.URL),
						DirectPath:    proto.String(up.DirectPath),
						MediaKey:      up.MediaKey,
						Mimetype:      proto.String("image/jpeg"),
						FileEncSHA256: up.FileEncSHA256,
						FileSHA256:    up.FileSHA256,
						FileLength:    proto.Uint64(uint64(len(raw))),
					},
				})
			} else {
				up, err := client.Upload(ctx, raw, whatsmeow.MediaDocument)
				if err != nil {
					continue
				}
				_, _ = client.SendMessage(ctx, jid, &waE2E.Message{
					DocumentMessage: &waE2E.DocumentMessage{
						Title:         proto.String(filepath.Base(cmd.Path)),
						FileName:      proto.String(filepath.Base(cmd.Path)),
						Caption:       proto.String(cmd.Caption),
						URL:           proto.String(up.URL),
						DirectPath:    proto.String(up.DirectPath),
						MediaKey:      up.MediaKey,
						Mimetype:      proto.String("application/octet-stream"),
						FileEncSHA256: up.FileEncSHA256,
						FileSHA256:    up.FileSHA256,
						FileLength:    proto.Uint64(uint64(len(raw))),
					},
				})
			}
		}
	}
}
